#!/bin/bash
# waits for each scene's two trainings, then runs post-processing + comparison
W=/home/sebastian/Desktop/kolo/work
cd $W
done_k() { grep -q "KRAQ_$1 EXIT=0" logs/kraq_queue.log logs/kraq_queue2.log 2>/dev/null; }
done_g() { grep -q "GS_$1 EXIT=0" logs/gsplat_queue.log 2>/dev/null; }
left="pool_1899 pool_1952 pool_joint"
declare -A kp gp
while [ -n "$left" ]; do
  for s in $left; do
    if done_k $s && [ -z "${kp[$s]}" ]; then kp[$s]=1; [ -f results/${s}_kraquasplat.ply ] || scripts/post_kraquasplat.sh $s > logs/post_kraq_$s.log 2>&1; echo "POST_KRAQ $s $?"; fi
    if done_g $s && [ -z "${gp[$s]}" ]; then gp[$s]=1; scripts/post_gsplat.sh $s > logs/post_gs_$s.log 2>&1; echo "POST_GS $s $?"; fi
    if [ -n "${kp[$s]}" ] && [ -n "${gp[$s]}" ]; then
      (source /home/sebastian/miniconda3/etc/profile.d/conda.sh; conda activate sfm; python scripts/compare_video.py $s) > logs/compare_$s.log 2>&1; echo "COMPARE $s $?"
      left=$(echo $left | tr ' ' '\n' | grep -v "^$s$" | tr '\n' ' ' | xargs)
    fi
  done
  sleep 30
done
echo FINALIZE_ALL_DONE
