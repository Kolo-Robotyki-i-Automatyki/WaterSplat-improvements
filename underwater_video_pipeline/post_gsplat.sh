#!/bin/bash
# usage: post_gsplat.sh NAME  -> copies final metrics, PLY and trajectory video of gsplat run to results/
set -e
NAME=$1
W=/home/sebastian/Desktop/kolo/work
R=$W/outputs/gsplat_$NAME
cp $R/stats/val_step29999.json $W/results/${NAME}_gsplat_eval.json
cp $(ls $R/ply/*.ply | tail -1) $W/results/${NAME}_gsplat.ply
v=$(ls $R/videos/*.mp4 2>/dev/null | tail -1); [ -n "$v" ] && cp "$v" $W/results/${NAME}_gsplat_flythrough.mp4
echo "post gsplat $NAME done"
# RGB-only version (gsplat writes [rgb | depth] side by side)
source /home/sebastian/miniconda3/etc/profile.d/conda.sh; conda activate sfm
f=$W/results/${NAME}_gsplat_flythrough.mp4
[ -f "$f" ] && ffmpeg -v error -y -i "$f" -vf "crop=iw/2:ih:0:0" -c:v libx264 -crf 18 -pix_fmt yuv420p $W/results/${NAME}_gsplat_flythrough_rgb.mp4
