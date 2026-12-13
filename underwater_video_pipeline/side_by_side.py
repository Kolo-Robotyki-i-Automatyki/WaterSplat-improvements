#!/usr/bin/env python
"""Side-by-side video of two splat methods rendered at the exact same camera path (all dataset cameras, time order).

usage: side_by_side.py NAME KRAQ_DIR GSPLAT_DIR GT_DIR FPS
Writes results/NAME_side_by_side.mp4  ([kraquasplat | gsplat])
   and results/NAME_side_by_side_gt.mp4  ([GT | kraquasplat | gsplat])
"""
import glob
import os
import subprocess
import sys

import cv2
import numpy as np

name, kdir, gdir, gtdir, fps = sys.argv[1:6]
W = "/home/sebastian/Desktop/kolo/work"
kr = {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(f"{kdir}/**/*.jpg", recursive=True)}
gs = {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(f"{gdir}/*.jpg")}
gt = {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(f"{gtdir}/**/*.*", recursive=True)}
keys = sorted(set(kr) & set(gs) & set(gt))
print(f"{len(keys)} common frames (kraq {len(kr)}, gsplat {len(gs)}, gt {len(gt)})")


def panel(path, text, w, h):
    im = cv2.imread(path)
    s = min(w / im.shape[1], h / im.shape[0])
    im = cv2.resize(im, (int(im.shape[1] * s), int(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
    out = np.zeros((h, w, 3), np.uint8)
    y, x = (h - im.shape[0]) // 2, (w - im.shape[1]) // 2
    out[y:y + im.shape[0], x:x + im.shape[1]] = im
    sc = w / 1280
    cv2.rectangle(out, (0, 0), (int((len(text) * 15 + 16) * sc), int(38 * sc)), (0, 0, 0), -1)
    cv2.putText(out, text, (int(8 * sc), int(28 * sc)), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * sc, (255, 255, 255), 2)
    return out


def write(frames_fn, out_mp4, size):
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}",
           "-r", fps, "-i", "-", "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p", out_mp4]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for k in keys:
        p.stdin.write(frames_fn(k).tobytes())
    p.stdin.close()
    p.wait()


pw, ph = 1280, 720
write(lambda k: np.hstack([panel(kr[k], "kraquasplat (WaterSplatting+3.1-3.3)", pw, ph),
                           panel(gs[k], "gsplat 1.6 (3DGS, AA)", pw, ph)]),
      f"{W}/results/{name}_side_by_side.mp4", (2 * pw, ph))
pw3, ph3 = 640, 360
write(lambda k: np.hstack([panel(gt[k], "GT (video)", pw3, ph3), panel(kr[k], "kraquasplat", pw3, ph3),
                           panel(gs[k], "gsplat", pw3, ph3)]),
      f"{W}/results/{name}_side_by_side_gt.mp4", (3 * pw3, ph3))
print("done")
