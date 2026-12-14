# WaterSplat-improvements

Research code for underwater 3D scene reconstruction with Gaussian Splatting, developed at the University of Warsaw. The `kraquasplat` implementation builds on [WaterSplatting](https://water-splatting.github.io/) and integrates with Nerfstudio.

## Projekt i finansowanie

**Opracowanie metody do modelowania den zbiorników wodnych bezzałogowym statkiem podwodnym**

- Numer umowy — SKN/SP/630912/2025
- Wykonawca — Uniwersytet Warszawski
- Realizacja — Interdyscyplinarne Koło Turniejów Naukowych UW

Projekt finansowany ze środków budżetu państwa, przyznanych przez Ministra Nauki i Szkolnictwa Wyższego w ramach Programu „Studenckie koła naukowe tworzą innowacje”.

[Informacje o programie](https://www.gov.pl/web/nauka/program-studenckie-kola-naukowe-tworza-innowacje) · [Oficjalne logotypy MNiSW](https://www.gov.pl/web/nauka/logotypy)

## Code and research outputs

- [`main`](https://github.com/Kolo-Robotyki-i-Automatyki/WaterSplat-improvements/tree/main) contains the base Nerfstudio integration and CUDA components.
- [`improvements-v2`](https://github.com/Kolo-Robotyki-i-Automatyki/WaterSplat-improvements/tree/improvements-v2) contains the experimental variants: image-complexity-guided densification (3.1), depth-dependent scaling of Gaussians (3.2), and an additional LPIPS-based perceptual loss term (3.3).
- [Video pipeline documentation](https://github.com/Kolo-Robotyki-i-Automatyki/WaterSplat-improvements/tree/improvements-v2/underwater_video_pipeline) describes frame selection, COLMAP camera estimation, dataset preparation, training, and rendering. Adapt the scripts' local paths to your environment before running them.
- [Exported Gaussian splat models](https://github.com/Kolo-Robotyki-i-Automatyki/WaterSplat-improvements/tree/improvements-v2/splats) include variants for the controlled pool scene `IMG_1952`. The scene was reconstructed from a separate recording made with an external camera.

The experiments compare renders of held-out views. On `IMG_1952`, two variants with the additional perceptual term achieved lower LPIPS-alex and lower PSNR than the standard WaterSplatting configuration. The comparison used 116 test frames, one scene, and one training run per variant.

## Installation

This implementation uses [Nerfstudio](https://docs.nerf.studio/index.html).

### Create environment
```bash
conda create --name kraquasplat -y python=3.8
conda activate kraquasplat
python -m pip install --upgrade pip
```

### Install this repository

```bash
# Install PyTorch
pip uninstall torch torchvision functorch tinycudann
pip install torch==2.1.2+cu118 torchvision==0.16.2+cu118 --extra-index-url https://download.pytorch.org/whl/cu118

# Install cuda-toolkit with conda
conda install -c "nvidia/label/cuda-11.8.0" cuda-toolkit

# Install tiny-cuda-nn
pip install ninja git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch

# Install nerfstudio
pip install nerfstudio==1.1.4
ns-install-cli

# Clone this repository and initialize its submodules
git clone --recurse-submodules https://github.com/Kolo-Robotyki-i-Automatyki/WaterSplat-improvements.git
cd WaterSplat-improvements
# For the experimental variants, switch branches before installing:
# git switch improvements-v2
# git submodule update --init --recursive
pip install --no-use-pep517 -e .
```

## Data Preprocessing
The upstream [SeaThru-NeRF](https://sea-thru-nerf.github.io/) example uses [COLMAP](https://github.com/colmap/colmap) camera parameters and `image_undistorter`. For the pool video workflow, see the linked pipeline documentation.
```bash
colmap image_undistorter \
  --image_path /your_path_to_dataset/SeathruNeRF_dataset/IUI3-RedSea/images_wb \
  --input_path /your_path_to_dataset/SeathruNeRF_dataset/IUI3-RedSea/colmap/sparse/0 \
  --output_path /your_path_to_dataset/undistorted_seathrunerf_dataset/IUI3-RedSea \
  --output_type COLMAP
```

## Training
To start the training on the undistorted SeaThru-NeRF dataset, run the following commands:
```bash
cd /your_path_to_repo/WaterSplat-improvements
ns-train kraquasplat --vis viewer+wandb colmap --downscale-factor 1 --colmap-path sparse --data /your_path_to_dataset/undistorted_seathrunerf_dataset/IUI3-RedSea --images-path images
```

Or, to start the training on the original [SeaThru-NeRF](https://sea-thru-nerf.github.io/) dataset, run the following commands:
```bash
cd /your_path_to_repo/WaterSplat-improvements
ns-train kraquasplat --vis viewer+wandb colmap --downscale-factor 1 --colmap-path sparse/0 --data /your_path_to_dataset/SeathruNeRF_dataset/IUI3-RedSea --images-path Images_wb
```
The upstream paper used the SeaThru-NeRF splits. The example commands above use the Nerfstudio defaults unless a split is configured explicitly.

## Evaluation

```bash
cd /your_path_to_repo/WaterSplat-improvements
ns-eval --load-config outputs/unnamed/kraquasplat/your_timestamp/config.yml --render-output-path renders/eval
```

## Interactive viewer
To start the viewer and explore the trained models, run one of the following:
```bash
ns-viewer --load-config outputs/unnamed/kraquasplat/your_timestamp/config.yml
```

## Rendering videos
To render a video on a trajectory (e.g., generated from the interactive viewer), run:
```bash
ns-render camera-path --load-config outputs/unnamed/kraquasplat/your_timestamp/config.yml --camera-path-filename /your_path_to_dataset/SeathruNeRF_dataset/IUI3-RedSea/camera_paths/your_trajectory.json --output-path renders/IUI3-RedSea/kraquasplat.mp4
```

Please note that the default output quality is lossy.

## Rendering dataset
To render testing set for a checkpoint, run:
```bash
ns-render dataset --load-config outputs/unnamed/kraquasplat/your_timestamp/config.yml --data /your_path_to_dataset/SeathruNeRF_dataset/IUI3-RedSea
```
Please note that the default output quality is lossy.
## Upstream acknowledgements
The original WaterSplatting work was supported by the Czech Science Foundation (GACR) EXPRO (grant no. 23-07973X), and by the Ministry of Education, Youth and Sports of the Czech Republic through the e-INFRA CZ (ID:90254).
Jonas Kulhanek acknowledges travel support from the European Union’s Horizon 2020 research and innovation programme under ELISE (grant no. 951847).

## License

See [LICENSE](LICENSE).

## Citation
For the original WaterSplatting method, cite:
```bibtex
@article{li2025watersplatting,
  title={{W}ater{S}platting: Fast Underwater {3D} Scene Reconstruction using Gaussian Splatting},
  author={Li, Huapeng and Song, Wenxuan and Xu, Tianao and Elsig, Alexandre and Kulhanek, Jonas},
  journal={3DV},
  year={2025}
}
```
