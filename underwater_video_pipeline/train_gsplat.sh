#!/bin/bash
# usage: train_gsplat.sh DATASET_DIR RESULT_NAME [extra simple_trainer args...]
# Latest gsplat (main, 1.6.0): adaptive density control (default strategy) + antialiasing + bilateral-grid
# per-frame appearance compensation. Tested on this data: MCMC builds near-camera fog (test PSNR 18 vs 23)
# and PPISP diverged, so both are off.
set -e
DATA=$1; NAME=$2; shift 2
source /home/sebastian/miniconda3/etc/profile.d/conda.sh
conda activate gsplat
cd /home/sebastian/Desktop/kolo/tools/gsplat/examples
python simple_trainer.py default --disable_viewer \
  --data_dir "$DATA" --data_factor 1 --test_every 8 \
  --result_dir /home/sebastian/Desktop/kolo/work/outputs/gsplat_$NAME \
  --antialiased --post_processing bilateral_grid \
  --max_steps 30000 --eval_steps 7000 30000 --save_steps 30000 --save_ply --ply_steps 30000 \
  "$@"
