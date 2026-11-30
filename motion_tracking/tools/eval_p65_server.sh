#!/usr/bin/env bash
# lab64: evaluate the pelvis-bounded OmniRetarget runs (omnip65) once all three
# checkpoints exist; no --video (frames are rendered offline with the CAD model,
# tools/render_cad.py). GPU from $1 (default 4).
set -uo pipefail
source /mnt/disks/ssd3/chanwoo/env.sh
export MJLAB_LOGS=$CW/src/mjlab/logs/rsl_rl CUDA_VISIBLE_DEVICES=${1:-4}
D=$CW/src/humanoid_sim/motion_tracking/data; OUT=$CW/runs/eval_out/12_PANDORA_v1arm_OmniRetarget_골반하한
cd $CW/src/mjlab
for m in beyondmimic deepmimic amp; do
  until ls $MJLAB_LOGS/full_pandora_arm_$m/*_omnip65*/model_2999.pt >/dev/null 2>&1; do sleep 60; done
done
echo "$(date +%F_%T) eval start"
uv run python $CW/src/humanoid_sim/motion_tracking/tools/eval_imitation.py \
  --motion $D/full_pandoraarm_omnip65_take2.npz --out $OUT --robot pandora_arm --full --run-name omnip65 \
  > $CW/runs/eval_12.log 2>&1
echo "$(date +%F_%T) eval done rc=$?"
