#!/usr/bin/env bash
# OmniRetarget experiment: when all three methods of a run tag finished (model_2999.pt),
# evaluate PD replay + DM + AMP + BM with video (same tool / settings as group 9).
#   systemd-run --user --unit=mjlab-evalomni tools/eval_omni.sh
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; D=$ROOT/data; OUT=$HOME/Desktop/모방학습_비교
LOGS=$HOME/mjlab/logs/rsl_rl
cd "$HOME/mjlab"
JOBS=(
  "omniret full_pandoraarm_omni_take2    10_PANDORA_v1arm_OmniRetarget"
  "omnicom full_pandoraarm_omnicom_take2 11_PANDORA_v1arm_OmniRetarget_COM"
)
for g in "${JOBS[@]}"; do
  read -r tag motion folder <<<"$g"
  for m in beyondmimic deepmimic amp; do
    echo "$(date +%F_%T) waiting for $m $tag"
    until ls $LOGS/full_pandora_arm_$m/*_${tag}/model_2999.pt >/dev/null 2>&1; do sleep 120; done
  done
  echo "$(date +%F_%T) eval $folder"
  MUJOCO_GL=egl flock /tmp/gpu0.lock $HOME/.local/bin/uv run python $ROOT/tools/eval_imitation.py \
    --motion "$D/$motion.npz" --out "$OUT/$folder" --robot pandora_arm --full --run-name "$tag" --video \
    > "$ROOT/logs/eval_$folder.log" 2>&1
  rc=$?
  systemd-run --user --wait --quiet -p MemoryMax=5G -p MemorySwapMax=0 \
    --working-directory="$HOME/mjlab" -E PATH="$PATH" \
    $HOME/.local/bin/uv run python "$ROOT/tools/eval_imitation.py" --compose-only \
    --out "$OUT/$folder" >> "$ROOT/logs/eval_$folder.log" 2>&1
  rc2=$?
  [[ $rc2 == 0 ]] && rm -rf "$OUT/$folder/_frames"
  echo "$(date +%F_%T) done $folder eval=$rc video=$rc2"
done
