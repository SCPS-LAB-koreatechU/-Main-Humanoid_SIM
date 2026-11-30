#!/usr/bin/env bash
# lab64: evaluate the three methods of a run tag once all checkpoints exist (no --video;
# frames are rendered offline with the CAD model by tools/render_cad.py).
#   eval_tag_server.sh <tag> <motion-npz-name> <out-folder-name> [gpu]
set -uo pipefail
source /mnt/disks/ssd3/chanwoo/env.sh
TAG=$1 MOTION=$2 NAME=$3
export MJLAB_LOGS=$CW/src/mjlab/logs/rsl_rl CUDA_VISIBLE_DEVICES=${4:-4}
D=$CW/src/humanoid_sim/motion_tracking/data; OUT=$CW/runs/eval_out/$NAME
cd $CW/src/mjlab
for m in beyondmimic deepmimic amp; do
  until ls $MJLAB_LOGS/full_pandora_arm_$m/*_${TAG}*/model_2999.pt >/dev/null 2>&1; do sleep 60; done
done
echo "$(date +%F_%T) eval start $NAME"
uv run python $CW/src/humanoid_sim/motion_tracking/tools/eval_imitation.py \
  --motion $D/$MOTION.npz --out $OUT --robot pandora_arm --full --run-name $TAG > $CW/runs/eval_$NAME.log 2>&1
echo "$(date +%F_%T) eval done $NAME rc=$?"
