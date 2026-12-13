#!/usr/bin/env python
"""Build a NEW smooth camera path (not the recorded robot trajectory) in the gsplat-normalized world frame.

Frame (Parser(normalize=True)): z is up, pool floor at z~0, objects within ~1 unit of the cluster centre.
Free-flying synthetic orbits show fog where the robot never was. So the path is one closed, smooth loop
around the object cluster built from viewpoints that are well covered:
  * candidate viewpoints = recorded cameras that look down at the object cluster from 0.4-1.1 units away,
  * one viewpoint per 360/N-degree sector around the cluster, visited in angular order (a tour the robot
    never flew),
  * a periodic Catmull-Rom spline through the positions and through the floor points they look at,
    Gaussian-smoothed, constant speed, horizon kept level (look-at with z up).
Saves work/paths/NAME.npz: c2w (N,4,4, OpenCV cams, gsplat frame), K, W, H, fps, plus the dataset cameras
(names + c2w) so other methods can align their own world frame to this one.

usage (env gsplat, cwd gsplat/examples): python make_path.py NAME [SECONDS] [FPS]
"""
import os
import sys

import numpy as np
from datasets.colmap import Parser

name = sys.argv[1]
secs = float(sys.argv[2]) if len(sys.argv) > 2 else 36
fps = int(sys.argv[3]) if len(sys.argv) > 3 else 30
W_ = "/home/sebastian/Desktop/kolo/work"
p = Parser(f"{W_}/datasets/{name}", factor=1, normalize=True, test_every=8)
UP = np.array([0.0, 0.0, 1.0])
FLOOR = 0.03

cam = p.camtoworlds[:, :3, 3]
fwd = p.camtoworlds[:, :3, 2]
# where each recorded camera's optical axis hits the floor
t = (FLOOR - cam[:, 2]) / np.minimum(fwd[:, 2], -1e-6)
hit = cam + t[:, None] * fwd
ok = (fwd[:, 2] < -0.25) & (fwd[:, 2] > -0.85) & (t > 0.2) & (t < 1.6)
C = np.median(hit[ok], 0)
C[2] = FLOOR
r = np.linalg.norm(cam[:, :2] - C[:2], axis=1)
dhit = np.linalg.norm(hit[:, :2] - C[:2], axis=1)
ok &= (r > 0.4) & (r < 1.1) & (dhit < 0.55) & (cam[:, 2] > 0.18)
ang = np.arctan2(cam[:, 1] - C[1], cam[:, 0] - C[0])
N = 14
keys = []
for b in range(N):
    lo, hi = -np.pi + 2 * np.pi * b / N, -np.pi + 2 * np.pi * (b + 1) / N
    idx = np.where(ok & (ang >= lo) & (ang < hi))[0]
    if len(idx):
        # most "typical" camera of the sector: median radius, height and hit distance
        feat = np.stack([r[idx], cam[idx, 2], dhit[idx]], 1)
        keys.append(idx[np.argmin(np.abs(feat - np.median(feat, 0)).sum(1))])
keys = np.array(keys)
print(f"{ok.sum()} usable recorded views, {len(keys)} sectors used, centre {C.round(2)}")
KP = cam[keys]
KT = 0.5 * hit[keys] + 0.5 * C      # look between what that view saw and the cluster centre


def catmull_closed(P, n_per):
    n = len(P); out = []
    for i in range(n):
        p0, p1, p2, p3 = P[(i - 1) % n], P[i], P[(i + 1) % n], P[(i + 2) % n]
        t0 = 0; t1 = t0 + np.linalg.norm(p1 - p0) ** 0.5 + 1e-6; t2 = t1 + np.linalg.norm(p2 - p1) ** 0.5 + 1e-6
        t3 = t2 + np.linalg.norm(p3 - p2) ** 0.5 + 1e-6
        for tt in np.linspace(t1, t2, n_per, endpoint=False):
            a1 = (t1 - tt) / (t1 - t0) * p0 + (tt - t0) / (t1 - t0) * p1
            a2 = (t2 - tt) / (t2 - t1) * p1 + (tt - t1) / (t2 - t1) * p2
            a3 = (t3 - tt) / (t3 - t2) * p2 + (tt - t2) / (t3 - t2) * p3
            b1 = (t2 - tt) / (t2 - t0) * a1 + (tt - t0) / (t2 - t0) * a2
            b2 = (t3 - tt) / (t3 - t1) * a2 + (tt - t1) / (t3 - t1) * a3
            out.append((t2 - tt) / (t2 - t1) * b1 + (tt - t1) / (t2 - t1) * b2)
    return np.array(out)


def smooth_closed(X, sigma):
    k = np.arange(-3 * sigma, 3 * sigma + 1); w = np.exp(-0.5 * (k / sigma) ** 2); w /= w.sum()
    return np.stack([np.convolve(np.concatenate([X[-len(k):, j], X[:, j], X[:len(k), j]]), w, "same")
                     [len(k):-len(k)] for j in range(X.shape[1])], 1)


n_per = 200
Pd = smooth_closed(catmull_closed(KP, n_per), n_per // 3)
Td = smooth_closed(catmull_closed(KT, n_per), n_per // 2)
seg = np.linalg.norm(np.diff(np.vstack([Pd, Pd[:1]]), axis=0), axis=1)
arc = np.concatenate([[0], np.cumsum(seg)])
nF = int(secs * fps)
s = np.linspace(0, arc[-1], nF, endpoint=False)
idx = np.arange(len(Pd) + 1)
fi = np.interp(s, arc, idx)
P = np.stack([np.interp(fi, idx, np.append(Pd[:, j], Pd[0, j])) for j in range(3)], 1)
T = np.stack([np.interp(fi, idx, np.append(Td[:, j], Td[0, j])) for j in range(3)], 1)


def look_at(pos, target):
    f = target - pos; f /= np.linalg.norm(f)
    rr = np.cross(f, UP); rr /= np.linalg.norm(rr)
    d = np.cross(f, rr)
    m = np.eye(4); m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = rr, d, f, pos
    return m


c2w = np.stack([look_at(a, b) for a, b in zip(P, T)])
Wd, Hd, f = 1920, 1080, 1250.0      # ~75 deg horizontal FOV
K = np.array([[f, 0, Wd / 2], [0, f, Hd / 2], [0, 0, 1]])
os.makedirs(f"{W_}/paths", exist_ok=True)
np.savez(f"{W_}/paths/{name}.npz", c2w=c2w, K=K, W=Wd, H=Hd, fps=fps, centre=C, key_pos=KP,
         ds_names=np.array([os.path.basename(n) for n in p.image_names]), ds_c2w=p.camtoworlds)
dmin = np.min(np.linalg.norm(P[:, None] - cam[None], axis=2), 1)
print(f"{name}: {nF} frames, loop length {arc[-1]:.2f}, z {P[:, 2].min():.2f}-{P[:, 2].max():.2f}, "
      f"distance to nearest recorded camera: median {np.median(dmin):.2f}, max {dmin.max():.2f}")
