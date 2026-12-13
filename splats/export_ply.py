#!/usr/bin/env python
"""Export a trained kraquasplat model to a standard 3DGS .ply (x, y, z, normals, f_dc, f_rest, opacity, scale, rot)
that common splat viewers (SuperSplat, antimatter15/splat, gsplat viewer, ...) can open.

- Only the gaussians ("object" layer) are exported. The water medium is an MLP evaluated per ray and has no
  PLY equivalent, so viewers show the scene without water (colours as if the water were removed).
- Improvement 3.2 v2 multiplies every scale at render time by S = clamp(0.5 + z / Dmax, 0.5, 1.5)
  (z: depth in the current camera, Dmax: scene-wide value stored in the checkpoint). A viewer does not do
  that, so for 3.2 v2 runs the factor is baked into the PLY: per gaussian, the median S over the training
  cameras that see it. Runs without 3.2 are exported unchanged.

usage: python export_ply.py RUN_DIR OUT.ply [DATASET_TRANSFORMS_JSON]
  RUN_DIR = outputs/<name>/kraquasplat-big/<timestamp> (with config.yml, dataparser_transforms.json,
  nerfstudio_models/). The dataset transforms.json is read from config.yml unless given.
"""
import glob
import json
import os
import re
import sys

import numpy as np
import torch
from plyfile import PlyData, PlyElement

run, out = sys.argv[1], sys.argv[2]
ckpt = sorted(glob.glob(os.path.join(run, "nerfstudio_models", "*.ckpt")))[-1]
sd = torch.load(ckpt, map_location="cpu")["pipeline"]
g = {k.split(".")[-1]: v.float().numpy() for k, v in sd.items() if ".gauss_params." in k}
n = g["means"].shape[0]
scales = g["scales"].copy()

dmax = float(sd["_model.dmax_scene"]) if "_model.dmax_scene" in sd else 0.0
cfg = open(os.path.join(run, "config.yml")).read()
uses_32 = re.search(r"uses_imprv_3_2: (true|false)", cfg)
if dmax > 0 and (uses_32 is None or uses_32.group(1) == "true"):
    if len(sys.argv) > 3:
        tj = sys.argv[3]
    else:
        data = re.search(r"\n\s+data: !!python/object/apply:pathlib.PosixPath\n((?:\s+- .*\n)+)", cfg)
        parts = [l.strip()[2:] for l in data.group(1).splitlines()]
        tj = os.path.join("/" + "/".join(parts[1:]), "transforms.json")
    meta = json.load(open(tj))
    dpt = json.load(open(os.path.join(run, "dataparser_transforms.json")))
    T, s = np.array(dpt["transform"]), dpt["scale"]
    frames = sorted(meta["frames"], key=lambda f: f["file_path"])
    train = [f for i, f in enumerate(frames) if i % 8 != 0]  # eval_mode interval, eval_interval 8
    train = train[:: max(1, len(train) // 120)]
    fx, fy, cx, cy = meta["fl_x"], meta["fl_y"], meta["cx"], meta["cy"]
    W, H = meta["w"], meta["h"]
    M = torch.tensor(g["means"], dtype=torch.float64)
    Ss = []
    for f in train:
        c2w = T @ np.array(f["transform_matrix"])            # to the nerfstudio training frame
        c2w[:3, 3] *= s
        R, C = torch.tensor(c2w[:3, :3]), torch.tensor(c2w[:3, 3])
        p = (M - C) @ R                                     # OpenGL camera: x right, y up, looks along -z
        z = -p[:, 2]
        u = fx * p[:, 0] / z.clamp(min=1e-6) + cx
        v = -fy * p[:, 1] / z.clamp(min=1e-6) + cy
        vis = (z > 0.01) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        S = (0.5 + z / dmax).clamp(0.5, 1.5)
        Ss.append(torch.where(vis, S, torch.tensor(float("nan"), dtype=S.dtype)))
    Ss = torch.stack(Ss, 1)
    Smed = torch.nanmedian(Ss, 1).values
    seen = torch.isfinite(Smed)
    Smed[~seen] = float(torch.nanmedian(Smed[seen]))
    scales += np.log(Smed.numpy()).astype(np.float32)[:, None]
    print(f"3.2 v2: Dmax {dmax:.3f}, baked median S per gaussian (median {float(Smed.median()):.3f}, "
          f"{int(seen.sum())}/{n} seen by the {len(train)} sampled training cameras)")

f_rest = g["features_rest"].transpose(0, 2, 1).reshape(n, -1)  # (N,15,3) -> channel-major (N,45)
cols = [("x", g["means"][:, 0]), ("y", g["means"][:, 1]), ("z", g["means"][:, 2]),
        ("nx", np.zeros(n)), ("ny", np.zeros(n)), ("nz", np.zeros(n))]
cols += [(f"f_dc_{i}", g["features_dc"][:, i]) for i in range(3)]
cols += [(f"f_rest_{i}", f_rest[:, i]) for i in range(f_rest.shape[1])]
cols += [("opacity", g["opacities"][:, 0])]
cols += [(f"scale_{i}", scales[:, i]) for i in range(3)]
cols += [(f"rot_{i}", g["quats"][:, i]) for i in range(4)]
ok = np.all(np.stack([np.isfinite(c) for _, c in cols], 1), 1)
arr = np.empty(int(ok.sum()), dtype=[(name, "f4") for name, _ in cols])
for name, c in cols:
    arr[name] = c[ok]
PlyData([PlyElement.describe(arr, "vertex")]).write(out)
print(f"{ckpt}: wrote {ok.sum()} / {n} gaussians to {out}")
