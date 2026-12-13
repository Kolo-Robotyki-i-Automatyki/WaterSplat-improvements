# Trained splats: pool scene IMG_1952 (improvements v2)

The three best kraquasplat variants with the **fixed (v2)** versions of the improvements (files 1–3) plus two baselines (files 4–5), stored as compressed PLY (`.compressed.ply`, see below).
- Scene: club pool recording IMG_1952 (iPhone, underwater).
- Frames: 922, of which 806 train and 116 test (every 8th frame).
- Camera poses: from COLMAP.
- Training: 15k steps.

Metrics are computed on the 116 test frames.

| file | variant | densification | 3.1 | 3.2 | 3.3 | PSNR ↑ | SSIM ↑ | LPIPS-alex ↓ | LPIPS-vgg ↓ | gaussians |
|---|---|---|---|---|---|---|---|---|---|---|
| `pool_1952_1_kraquasplat_v2_31_33.compressed.ply` | 3.1 v2 + 3.3 v2 (sharpest details) | yes | v2 | – | v2 | 24.20 | 0.881 | **0.231** | 0.335† | 597k |
| `pool_1952_2_kraquasplat_v2_no_densify.compressed.ply` | default parameters + 3.2 v2 + 3.3 v2 | no* | (inactive) | v2 | v2 | **24.66** | **0.885** | 0.234 | 0.348† | 195k |
| `pool_1952_3_kraquasplat_v2_all.compressed.ply` | all three v2 | yes | v2 | v2 | v2 | 24.16 | 0.880 | 0.233 | 0.335† | 641k |

Baselines for comparison (no club improvements):

| file | method | densification | PSNR ↑ | SSIM ↑ | LPIPS-alex ↓ | LPIPS-vgg ↓ | gaussians |
|---|---|---|---|---|---|---|---|
| `pool_1952_4_watersplatting_standard.compressed.ply` | plain WaterSplatting (kraquasplat with all improvements off), default parameters, 15k steps | no* | **24.87** | **0.885** | 0.245 | 0.367 | 195k |
| `pool_1952_5_gsplat.compressed.ply` | gsplat 1.6 (`simple_trainer`, plain 3DGS, no water model), 30k steps, antialiasing, bilateral grid | yes | 22.49 | 0.873 | 0.201 | 0.334 | 390k |

The gsplat file has two differences from the others:
- **Coordinate frame.** It is in gsplat's own frame (COLMAP poses with `normalize_world_space`), not the nerfstudio frame, so it does not overlap the other files without alignment.
- **No bilateral grid.** The bilateral grid (per-image colour correction used in training and eval) is not part of the file.

For reference, plain WaterSplatting with densification (not exported here) scores PSNR 24.31, LPIPS-alex 0.258, LPIPS-vgg 0.378. Plain WaterSplatting with default parameters is file 4 above.

So the v2 improvements do not raise PSNR on this scene. They make details sharper (lower LPIPS), and only 3.3 is responsible for that.

\* With the default `reset_alpha_every=5`, densification never runs on more than ~400 training images, so 3.1 has nothing to split. "Densification: yes" means `--pipeline.model.reset-alpha-every 30`.
† 3.3 v2 trains on LPIPS-vgg, so for those rows LPIPS-alex is the fair perceptual metric.

Each run is a single training run on a single scene. Treat PSNR differences below ~0.15 dB as noise.

## What is (and is not) in the files

- **Gaussians only.** The files contain only the gaussians: position, SH colour of degree 3, opacity, scale, rotation.
- **No water.** The water medium is a per-ray MLP with no splat-file equivalent, so viewers show the scene without water. Colours look like the `rgb_clear` output, slightly pinkish, not like the blue recording.
- **3.2 v2 scale is baked in (files 2–3).** In kraquasplat every scale is multiplied at render time by `S = clamp(0.5 + z/Dmax, 0.5, 1.5)`, where `z` is the depth in the current camera and `Dmax = 1.056` is stored in the checkpoint. Viewers do not do this. `export_ply.py` therefore multiplies each scale by the median `S` over the training cameras that see the gaussian, which is 1.23–1.34 on average. Without this, the splats would look about 25% too small.
- **Coordinates and units.** The files use the nerfstudio training frame (COLMAP poses after `dataparser_transforms.json`), with arbitrary units because SfM has no metric scale.
- **Best viewing positions.** Splats look best from positions near the recorded path. From far away, floaters and oversized gaussians from grazing views become visible.

Open the files in SuperSplat (https://superspl.at/editor) or the PlayCanvas engine, which read `.compressed.ply` directly. For a viewer that needs a standard 3DGS `.ply`, convert back with PlayCanvas splat-transform:
```bash
npx @playcanvas/splat-transform pool_1952_1_kraquasplat_v2_31_33.compressed.ply out.ply
```

## Reproducing

Training uses `ns-train kraquasplat-big` as in `underwater_video_pipeline/train_kraquasplat.sh`. Variant flags, all `--pipeline.model.`:

| file | flags |
|---|---|
| 1 | `reset-alpha-every 30 imprv-3-1-v2 True uses-imprv-3-2 False imprv-3-3-v2 True` |
| 2 | `imprv-3-1-v2 True imprv-3-2-v2 True imprv-3-3-v2 True` (default reset-alpha-every 5) |
| 3 | `reset-alpha-every 30 imprv-3-1-v2 True imprv-3-2-v2 True imprv-3-3-v2 True` |
| 4 | `uses-imprv-3-1 False uses-imprv-3-2 False uses-imprv-3-3 False` (default reset-alpha-every 5) |
| 5 | gsplat 1.6 `examples/simple_trainer.py default --data_factor 1 --test_every 8 --antialiased --post_processing bilateral_grid --max_steps 30000` |

To export a trained run:
```bash
python splats/export_ply.py outputs/<name>/kraquasplat-big/<timestamp> out.ply
npx @playcanvas/splat-transform out.ply out.compressed.ply
```

The code changes behind v2 are in the commits "Improvement 3.1 v2", "Improvement 3.2 v2" and "Improvement 3.3 v2" on this branch. All v2 behaviour is opt-in through the `imprv-3-X-v2` flags; without them the original versions run.

## Compression

The files are compressed PLY in the PlayCanvas/SuperSplat layout, made with `@playcanvas/splat-transform` 3.12.0 from the full `.ply` exports. Gaussians are quantised in chunks of 256, with SH as 8 bit.

| | |
|---|---|
| total size | 118 MB for five files (full `.ply`: 495 MB) |
| largest file | 39 MB, so no Git LFS is needed |
| quality cost | 0.016 dB PSNR, measured by rendering the test views with kraquasplat for files 1 and 4 |

The same tool also writes `.sog` (18× smaller, −0.24 dB) and `.spz` (15× smaller, −0.38 dB on these scenes). The higher loss comes from coarser SH quantisation, so this folder uses `.compressed.ply`.
