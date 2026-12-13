#!/bin/bash
# usage: merge_sfm.sh OUT_WS VIDEO1 VIDEO2  — merges per-video COLMAP DBs, adds cross-video vocab-tree matches, global mapping
set -e
OUT=$1; V1=$2; V2=$3
S=/home/sebastian/Desktop/kolo/work/sfm
source /home/sebastian/miniconda3/etc/profile.d/conda.sh; conda activate sfm
rm -rf "$OUT"; mkdir -p "$OUT/images" "$OUT/sparse"
ln -s $S/$V1/images/$V1 "$OUT/images/$V1"; ln -s $S/$V2/images/$V2 "$OUT/images/$V2"
cd "$OUT"
colmap database_merger --database_path1 $S/$V1/database.db --database_path2 $S/$V2/database.db --merged_database_path database.db > log_merge.txt 2>&1
colmap vocab_tree_matcher --database_path database.db --VocabTreeMatching.num_images 60 \
  --FeatureMatching.guided_matching 1 --FeatureMatching.num_threads 8 > log_vocab.txt 2>&1
colmap global_mapper --database_path database.db --image_path images --output_path sparse > log_mapper.txt 2>&1
for m in sparse/*/; do echo "== $m"; colmap model_analyzer --path "$m" 2>&1 | grep -E "Cameras|Registered images|Points:|Mean reprojection" | sed 's/.*\] //' | tr '\n' ' '; echo; done
