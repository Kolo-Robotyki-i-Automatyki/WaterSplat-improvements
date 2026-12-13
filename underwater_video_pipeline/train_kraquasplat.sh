#!/bin/bash
# usage: train_kraquasplat.sh DATASET_DIR EXPERIMENT_NAME [extra ns-train model args...]
set -e
DATA=$1; NAME=$2; shift 2
source /home/sebastian/miniconda3/etc/profile.d/conda.sh
conda activate kraquasplat
cd /home/sebastian/Desktop/kolo/WaterSplat-improvements
ns-train kraquasplat-big --vis tensorboard \
  --output-dir /home/sebastian/Desktop/kolo/work/outputs --experiment-name "$NAME" \
  --pipeline.datamanager.complexity-map-path /home/sebastian/Desktop/kolo/work/cache/cmaps_$NAME \
  --pipeline.datamanager.cache-images-type uint8 \
  "$@" \
  nerfstudio-data --data "$DATA" --load-3D-points True --downscale-factor 1 \
  --eval-mode interval --eval-interval 8
