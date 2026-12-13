#!/usr/bin/env python
"""Render a kraquasplat (nerfstudio) model along work/paths/NAME.npz, which is defined in the gsplat world frame.

The two frames differ by a similarity transform (both come from the same COLMAP model). It is estimated
from the camera centres of the shared dataset images (Umeyama). The camera convention also differs:
gsplat uses OpenCV (x right, y down, z forward), nerfstudio uses OpenGL (x right, y up, z back).
usage (env kraquasplat): render_kraq_path.py NAME CONFIG OUT_DIR [OUTPUT=rgb]
"""
import os, sys
from pathlib import Path
import cv2, numpy as np, torch
from nerfstudio.cameras.cameras import Cameras, CameraType
from nerfstudio.utils.eval_utils import eval_setup

name, cfg, out = sys.argv[1:4]
key = sys.argv[4] if len(sys.argv) > 4 else "rgb"
os.makedirs(out, exist_ok=True)
d = np.load(f"/home/sebastian/Desktop/kolo/work/paths/{name}.npz")
_, pipe, _, _ = eval_setup(Path(cfg), test_mode="test")
dm = pipe.datamanager
ns = {}
for outs in [dm.train_dataparser_outputs, dm.eval_dataset._dataparser_outputs]:
    for fn, c in zip(outs.image_filenames, outs.cameras.camera_to_worlds):
        ns[os.path.basename(str(fn))] = c.cpu().numpy()
names = [n for n in d["ds_names"] if n in ns]
gs = {n: c for n, c in zip(d["ds_names"], d["ds_c2w"])}
A = np.stack([gs[n][:3, 3] for n in names]); B = np.stack([ns[n][:3, 3] for n in names])
ma, mb = A.mean(0), B.mean(0); a, b = A - ma, B - mb
U, S, Vt = np.linalg.svd(b.T @ a / len(A))
D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
R = U @ D @ Vt; s = np.trace(np.diag(S) @ D) / (a ** 2).sum(1).mean(); t = mb - s * R @ ma
flip = np.diag([1.0, -1.0, -1.0])
res = np.linalg.norm((s * (R @ A.T)).T + t - B, axis=1)
rot_err = [np.degrees(np.arccos(np.clip((np.trace((R @ gs[n][:3, :3] @ flip).T @ ns[n][:3, :3]) - 1) / 2, -1, 1)))
           for n in names]
print(f"aligned {len(names)} cams: scale {s:.4f}, centre residual {res.mean():.2e}, rot error max {max(rot_err):.3f} deg")
K = d["K"]; W, H = int(d["W"]), int(d["H"])
for i, c2w in enumerate(d["c2w"]):
    m = np.eye(4)[:3]
    m[:, :3] = R @ c2w[:3, :3] @ flip
    m[:, 3] = s * R @ c2w[:3, 3] + t
    cam = Cameras(camera_to_worlds=torch.tensor(m, dtype=torch.float32)[None], fx=float(K[0, 0]), fy=float(K[1, 1]),
                  cx=float(K[0, 2]), cy=float(K[1, 2]), width=W, height=H,
                  camera_type=CameraType.PERSPECTIVE).to(pipe.device)
    with torch.no_grad():
        o = pipe.model.get_outputs_for_camera(cam)
    im = (o[key].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    cv2.imwrite(f"{out}/{i:05d}.jpg", cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    if i % 200 == 0:
        print(i, flush=True)
print("kraq path render done", len(d["c2w"]))
