#!/bin/bash
# usage: post_kraquasplat.sh NAME   (uses latest run in outputs/NAME/kraquasplat-big/)
# -> eval.json (+eval_renders), fly-through video along test cameras, 3DGS .ply
set -e
NAME=$1
W=/home/sebastian/Desktop/kolo/work
RUN=$(ls -d $W/outputs/$NAME/kraquasplat-big/*/ | tail -1)
source /home/sebastian/miniconda3/etc/profile.d/conda.sh
conda activate kraquasplat
export PATH=$PATH:/home/sebastian/miniconda3/bin   # ffmpeg for ns-render
cd /home/sebastian/Desktop/kolo/WaterSplat-improvements
[ -f $RUN/eval.json ] || ns-eval --load-config $RUN/config.yml --output-path $RUN/eval.json --render-output-path $RUN/eval_renders
ns-render interpolate --load-config $RUN/config.yml --pose-source train --interpolation-steps 1 \
  --frame-rate 24 --rendered-output-names rgb --output-path $W/results/${NAME}_kraquasplat_flythrough.mp4
ns-render interpolate --load-config $RUN/config.yml --pose-source train --interpolation-steps 1 \
  --frame-rate 24 --rendered-output-names rgb_clear --output-path $W/results/${NAME}_kraquasplat_flythrough_waterremoved.mp4
python $W/scripts/export_kraquasplat_ply.py $RUN $W/results/${NAME}_kraquasplat.ply
cp $RUN/eval.json $W/results/${NAME}_kraquasplat_eval.json
