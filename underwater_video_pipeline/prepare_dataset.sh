#!/bin/bash
# usage: prepare_dataset.sh SPARSE_MODEL_DIR IMAGE_DIR OUT_DIR
# Undistorts a COLMAP model to PINHOLE (for gsplat: OUT/images + OUT/sparse/0)
# and writes nerfstudio transforms.json + sparse_pc.ply (for kraquasplat / ns-train).
set -e
MODEL=$1; IMGS=$2; OUT=$3
source /home/sebastian/miniconda3/etc/profile.d/conda.sh
conda activate sfm
rm -rf "$OUT"; mkdir -p "$OUT"
colmap image_undistorter --image_path "$IMGS" --input_path "$MODEL" --output_path "$OUT" \
  --output_type COLMAP --max_image_size 1920 > "$OUT/log_undistort.txt" 2>&1
mkdir -p "$OUT/sparse/0" && mv "$OUT"/sparse/*.bin "$OUT/sparse/0/"
rm -rf "$OUT/stereo" "$OUT"/run-colmap-*.sh
conda activate kraquasplat
python - "$OUT" <<'EOF'
import sys
from pathlib import Path
from nerfstudio.process_data.colmap_utils import colmap_to_json
out = Path(sys.argv[1])
n = colmap_to_json(recon_dir=out / "sparse/0", output_dir=out, ply_filename="sparse_pc.ply", keep_original_world_coordinate=False, use_single_camera_mode=False)
print("frames in transforms.json:", n)
EOF
