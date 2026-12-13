#!/usr/bin/env python
"""Render a gsplat simple_trainer checkpoint at every COLMAP camera of the dataset (raw render, no bilateral grid).

usage (env gsplat, cwd = gsplat/examples): python render_gsplat_cameras.py DATA_DIR CKPT OUT_DIR
Writes OUT_DIR/<image_stem>.jpg, so the frames match ns-render dataset output 1:1.
"""
import os
import sys

import cv2
import numpy as np
import torch
from datasets.colmap import Parser
from gsplat.rendering import rasterization

data_dir, ckpt_path, out_dir = sys.argv[1:4]
os.makedirs(out_dir, exist_ok=True)
parser = Parser(data_dir=data_dir, factor=1, normalize=True, test_every=8)
splats = torch.load(ckpt_path, map_location="cuda", weights_only=False)["splats"]
means = splats["means"]
quats = splats["quats"]
scales = torch.exp(splats["scales"])
opac = torch.sigmoid(splats["opacities"])
colors = torch.cat([splats["sh0"], splats["shN"]], 1)
sh_degree = int(np.sqrt(colors.shape[1]) - 1)
print(f"{len(means)} gaussians, sh {sh_degree}, {len(parser.image_names)} cameras")

with torch.no_grad():
    for i, name in enumerate(parser.image_names):
        cid = parser.camera_ids[i]
        K = torch.tensor(parser.Ks_dict[cid], dtype=torch.float32, device="cuda")[None]
        w, h = parser.imsize_dict[cid]
        c2w = torch.tensor(parser.camtoworlds[i], dtype=torch.float32, device="cuda")
        viewmat = torch.linalg.inv(c2w)[None]
        img, _, _ = rasterization(means, quats, scales, opac, colors, viewmat, K, w, h,
                                  sh_degree=sh_degree, near_plane=0.01, far_plane=1e10,
                                  rasterize_mode="antialiased", packed=False)
        im = (img[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        cv2.imwrite(f"{out_dir}/{os.path.splitext(os.path.basename(name))[0]}.jpg",
                    cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        if i % 200 == 0:
            print(i, name, flush=True)
print("done")
