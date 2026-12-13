#!/usr/bin/env python
"""Side-by-side comparison on the held-out test frames (every 8th frame, identical split for both methods):
[ ground truth | kraquasplat (WaterSplatting + improvements) | gsplat ] -> mp4 + a still grid.

usage: compare_video.py NAME
"""
import glob
import os
import subprocess
import sys

import cv2
import numpy as np

NAME = sys.argv[1]
W = "/home/sebastian/Desktop/kolo/work"
kr = sorted(glob.glob(f"{W}/outputs/{NAME}/kraquasplat-big/*/"))[-1] + "eval_renders"
gs = f"{W}/outputs/gsplat_{NAME}/renders"
step = max(int(os.path.basename(p).split("_")[1][4:]) for p in glob.glob(f"{gs}/val_step*_0000.png"))
n = len(glob.glob(f"{kr}/eval_gt_*.png"))
out_dir = f"{W}/results/compare_{NAME}"
os.makedirs(out_dir, exist_ok=True)


def label(im, text):
    cv2.rectangle(im, (0, 0), (len(text) * 13 + 12, 30), (0, 0, 0), -1)
    cv2.putText(im, text, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return im


frames = []
for i in range(n):
    gt = cv2.imread(f"{kr}/eval_gt_{i:04d}.png")
    k = cv2.imread(f"{kr}/eval_rgb_{i:04d}.png")
    g = cv2.imread(f"{gs}/val_step{step}_{i:04d}.png")
    g = g[:, g.shape[1] // 2:]  # gsplat saves [GT | render]
    h, w = gt.shape[:2]
    k = cv2.resize(k, (w, h)); g = cv2.resize(g, (w, h))
    row = np.hstack([label(gt.copy(), "GT"), label(k, "kraquasplat"), label(g, "gsplat")])
    s = 1920 / row.shape[1]
    row = cv2.resize(row, (1920, int(row.shape[0] * s) // 2 * 2), interpolation=cv2.INTER_AREA)
    cv2.imwrite(f"{out_dir}/{i:04d}.jpg", row, [cv2.IMWRITE_JPEG_QUALITY, 92])
    frames.append(row)
subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "4", "-i", f"{out_dir}/%04d.jpg",
                "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", f"{W}/results/{NAME}_compare_test_views.mp4"],
               check=True)
pick = np.linspace(0, n - 1, 6).astype(int)
cv2.imwrite(f"{W}/results/{NAME}_compare_grid.jpg", np.vstack([frames[i] for i in pick]),
            [cv2.IMWRITE_JPEG_QUALITY, 90])
print(f"{NAME}: {n} test frames, gsplat step {step}")
