#!/usr/bin/env bash
# lab64: evaluate OmniRetarget runs (same tool/settings as local eval_omni.sh) on GPU 5 once all checkpoints exist.
set -uo pipefail
source /mnt/disks/ssd3/chanwoo/env.sh
export MJLAB_LOGS=$CW/src/mjlab/logs/rsl_rl CUDA_VISIBLE_DEVICES=5
D=$CW/src/humanoid_sim/motion_tracking/data; OUT=$CW/runs/eval_out
cd $CW/src/mjlab
for g in "omnicom full_pandoraarm_omnicom_take2 11_PANDORA_v1arm_OmniRetarget_COM" \
         "omniret full_pandoraarm_omni_take2 10_PANDORA_v1arm_OmniRetarget"; do
  read -r tag motion folder <<<"$g"
  for m in beyondmimic deepmimic amp; do
    until ls $MJLAB_LOGS/full_pandora_arm_$m/*_${tag}/model_2999.pt >/dev/null 2>&1; do sleep 60; done
  done
  echo "$(date +%F_%T) eval $folder"
  uv run python $CW/src/humanoid_sim/motion_tracking/tools/eval_imitation.py \
    --motion $D/$motion.npz --out $OUT/$folder --robot pandora_arm --full --run-name $tag --video \
    > $CW/runs/eval_$folder.log 2>&1
  echo "$(date +%F_%T) done $folder rc=$?"
done
