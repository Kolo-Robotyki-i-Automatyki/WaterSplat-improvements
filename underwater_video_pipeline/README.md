# Underwater video → Gaussian splat pipeline

These scripts turn iPhone videos recorded in the club pool into splats. They were used for the December 2026 pool recordings (`IMG_18xx` and `IMG_19xx` `.MOV`). Paths inside the scripts point to `/home/sebastian/Desktop/kolo/work`; adjust them before reuse.

Conda environments:
- `sfm`: COLMAP 4.2.1 with CUDA, plus ffmpeg with libplacebo.
- `kraquasplat`: this repo.
- `gsplat`: gsplat `main` 1.6.0, torch 2.9.1 cu128, run through `examples/simple_trainer.py`.

| Step | Script | Notes |
|---|---|---|
| 1. Frames | `extract_candidates.py VIDEO OUT` | HLG HDR → SDR tonemap (libplacebo bt.2390), long side 1920. Keeps the sharpest frame (Laplacian variance) of every 15 frames, which gives 4 fps of candidates, and writes per-frame metrics to CSV. |
| 2. SfM per video | `run_sfm.sh WS` | SIFT on CPU with domain-size pooling and affine shape, sequential matching with vocab-tree loop detection, then `global_mapper`. Uses an OPENCV intrinsics prior: f≈1100 px at 1920 width, k1≈0.35, k2≈0.3. The flat port underwater gives strong pincushion distortion. |
| 3. Join videos | `merge_sfm.sh OUT V1 V2` | `database_merger` plus cross-video vocab-tree matching, then global mapping. Works only if nothing in the scene moved between the recordings. |
| 4. Clean | `colmap image_deleter` + `bundle_adjuster` | Remove frames above the water surface. They have different refraction, so they corrupt the intrinsics. |
| 5. Dataset | `prepare_dataset.sh MODEL IMAGES OUT` | Undistorts to PINHOLE. Writes `images/` and `sparse/0` for gsplat, and `transforms.json` and `sparse_pc.ply` for nerfstudio. |
| 6. Train | `train_kraquasplat.sh DATA NAME --pipeline.model.reset-alpha-every 30` / `train_gsplat.sh DATA NAME` | Both use the same test split: every 8th frame. |
| 7. Outputs | `post_kraquasplat.sh`, `post_gsplat.sh`, `compare_video.py`, `export_kraquasplat_ply.py` | Metrics JSON, fly-through videos, PLY files, and a GT / kraquasplat / gsplat comparison. |

Findings on this data:
- **kraquasplat needs `--pipeline.model.reset-alpha-every 30` for video datasets.** With the default value of 5, densification is gated by `step % 500 > num_train_images + 100`. With more than about 400 training images this is never true, so the model silently stays at the SfM point count. The model now prints a warning in that case.
- **In gsplat, MCMC and PPISP were unstable on this pool footage.**
  - MCMC put near-camera "fog" Gaussians that explain frame-specific caustics and surface reflections (test PSNR about 18 vs about 23).
  - PPISP diverged.
  - The default ADC strategy with antialiasing and a bilateral grid worked.
- **When the camera looks up, the water surface acts as a mirror (total internal reflection).** SfM triangulates the reflected objects as a consistent mirrored world above the surface, and both methods reconstruct it.

Results on held-out frames (every 8th frame; PSNR / SSIM / LPIPS):

| scene (frames) | kraquasplat defaults | kraquasplat reset-alpha-every 30 | gsplat (default+AA+bilagrid) |
|---|---|---|---|
| IMG_1952 (922) | **24.90 / 0.886 / 0.198** | 22.68 / 0.868 / 0.235 | 22.49 / 0.873 / 0.201 |
| IMG_1899 (587) | – | 21.74 / 0.826 / 0.273 | **23.28 / 0.863 / 0.213** |
| IMG_1951+1952 (1377) | – | 20.49 / 0.851 / 0.306 | **21.49 / 0.852 / 0.240** |

Enabling densification in kraquasplat on video data adds floaters, because frame-specific caustics and reflections get memorized. The un-densified default run scores best numerically but looks softer. gsplat gives the sharpest results with the fewest floaters.
