#!/usr/bin/env python
"""Export the Gaussians of a kraquasplat checkpoint to a standard 3DGS .ply
(x,y,z,normals,f_dc,f_rest,opacity,scale,rot) readable by common splat viewers.
The water medium (MLP) is not part of the PLY, so viewers show the 'object' layer only.
Note: Improvement 3.2 rescales splats per view at render time; the PLY stores raw scales.

usage: export_kraquasplat_ply.py RUN_DIR OUT.ply
"""
import glob
import os
import sys

import numpy as np
import torch
from plyfile import PlyData, PlyElement

run, out = sys.argv[1], sys.argv[2]
ckpt = sorted(glob.glob(os.path.join(run, "nerfstudio_models", "*.ckpt")))[-1]
sd = torch.load(ckpt, map_location="cpu")["pipeline"]
g = {k.split(".")[-1]: v.float().numpy() for k, v in sd.items() if ".gauss_params." in k}
n = g["means"].shape[0]
f_rest = g["features_rest"].transpose(0, 2, 1).reshape(n, -1)  # (N,15,3) -> channel-major (N,45)
cols = [("x", g["means"][:, 0]), ("y", g["means"][:, 1]), ("z", g["means"][:, 2]),
        ("nx", np.zeros(n)), ("ny", np.zeros(n)), ("nz", np.zeros(n))]
cols += [(f"f_dc_{i}", g["features_dc"][:, i]) for i in range(3)]
cols += [(f"f_rest_{i}", f_rest[:, i]) for i in range(f_rest.shape[1])]
cols += [("opacity", g["opacities"][:, 0])]
cols += [(f"scale_{i}", g["scales"][:, i]) for i in range(3)]
cols += [(f"rot_{i}", g["quats"][:, i]) for i in range(4)]
ok = np.all(np.stack([np.isfinite(c) for _, c in cols], 1), 1)
arr = np.empty(int(ok.sum()), dtype=[(name, "f4") for name, _ in cols])
for name, c in cols:
    arr[name] = c[ok]
PlyData([PlyElement.describe(arr, "vertex")]).write(out)
print(f"{ckpt}: wrote {ok.sum()} / {n} gaussians to {out}")
