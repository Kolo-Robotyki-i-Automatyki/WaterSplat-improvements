#!/bin/bash
# usage: run_sfm.sh WORKSPACE  (WORKSPACE/images/<video>/*.jpg must exist)
# SIFT (CPU, DSP+affine) -> sequential matching with loop detection -> mapper.
# Intrinsics prior for iPhone 16 Pro behind a flat port underwater (estimated from IMG_1946 self-calibration):
#   f ~ 1100 px at 1920 long side, k1 ~ 0.35, k2 ~ 0.3 (pincushion from refraction).
set -e
WS=$1
MAPPER=${MAPPER:-global_mapper}
THREADS=${THREADS:-8}
source /home/sebastian/miniconda3/etc/profile.d/conda.sh
conda activate sfm
cd "$WS"
rm -rf database.db* sparse && mkdir -p sparse
first=$(find images -name '*.jpg' | head -1)
read W H < <(python -c "import cv2,sys; im=cv2.imread('$first'); print(im.shape[1], im.shape[0])")
PARAMS="1100,1100,$((W/2)),$((H/2)),0.35,0.3,0,0"
colmap feature_extractor --database_path database.db --image_path images \
  --ImageReader.camera_model OPENCV --ImageReader.single_camera_per_folder 1 \
  --ImageReader.camera_params "$PARAMS" \
  --SiftExtraction.max_num_features 8192 --SiftExtraction.estimate_affine_shape 1 \
  --SiftExtraction.domain_size_pooling 1 --FeatureExtraction.use_gpu 0 \
  --FeatureExtraction.num_threads $THREADS > log_features.txt 2>&1
colmap sequential_matcher --database_path database.db \
  --SequentialMatching.overlap 25 --SequentialMatching.quadratic_overlap 1 \
  --SequentialMatching.loop_detection 1 --SequentialMatching.loop_detection_period 3 \
  --SequentialMatching.loop_detection_num_images 50 \
  --FeatureMatching.guided_matching 1 > log_matching.txt 2>&1
if [ "$MAPPER" = "global_mapper" ]; then
  colmap global_mapper --database_path database.db --image_path images --output_path sparse > log_mapper.txt 2>&1
else
  colmap mapper --database_path database.db --image_path images --output_path sparse \
    --Mapper.ba_refine_principal_point 0 --Mapper.num_threads $THREADS > log_mapper.txt 2>&1
fi
for m in sparse/*/; do
  echo "== $WS $m"; colmap model_analyzer --path "$m" 2>&1 | grep -E "Registered images|Points|Mean reprojection" | sed 's/.*\] //' | tr '\n' ' '; echo
done
