#!/usr/bin/env python
"""Render a gsplat checkpoint along work/paths/NAME.npz (gsplat frame). usage: render_gsplat_path.py NAME CKPT OUT_DIR"""
import os, sys
import cv2, numpy as np, torch
from gsplat.rendering import rasterization

name, ckpt, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
d = np.load(f"/home/sebastian/Desktop/kolo/work/paths/{name}.npz")
sp = torch.load(ckpt, map_location="cuda", weights_only=False)["splats"]
colors = torch.cat([sp["sh0"], sp["shN"]], 1)
args = (sp["means"], sp["quats"], torch.exp(sp["scales"]), torch.sigmoid(sp["opacities"]), colors)
K = torch.tensor(d["K"], dtype=torch.float32, device="cuda")[None]
W, H = int(d["W"]), int(d["H"])
with torch.no_grad():
    for i, c2w in enumerate(d["c2w"]):
        vm = torch.linalg.inv(torch.tensor(c2w, dtype=torch.float32, device="cuda"))[None]
        img, _, _ = rasterization(*args, vm, K, W, H, sh_degree=int(np.sqrt(colors.shape[1]) - 1),
                                  near_plane=0.01, far_plane=1e10, rasterize_mode="antialiased")
        im = (img[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        cv2.imwrite(f"{out}/{i:05d}.jpg", cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
print("gsplat path render done", len(d["c2w"]))
