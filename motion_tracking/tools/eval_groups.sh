#!/usr/bin/env bash
# After each training group finishes (its BeyondMimic run has the final
# checkpoint), evaluate it with video. GPU part under /tmp/gpu0.lock (shared with
# the training queue), video composition on the CPU afterwards.
#   systemd-run --user --unit=mjlab-evalq tools/eval_groups.sh
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; D=$ROOT/data; OUT=$HOME/Desktop/모방학습_비교
E="$HOME/.local/bin/uv run python $ROOT/tools/eval_imitation.py"
LOGS=$HOME/mjlab/logs/rsl_rl
cd "$HOME/mjlab"
# robot  full  run-tag  motion  output-folder
JOBS=(
  "pandora_arm 1 take2     full_pandoraarm_take2          9_PANDORA_v1arm_결합_전신"
  "v1arm       0 realgain  upper_v1arm_take2              3_v1arm_상체_손목고정"
  "v1arm_wrist 0 realgain  upper_v1armwrist_rt_take2      7_v1arm_상체_손목포함_재리타겟"
  "v1arm       1 realgain  full_v1arm_take2               4_v1arm_전신_서서팔동작"
  "v1arm_wrist 1 realgain  full_v1armwrist_feasible_take2 5_v1arm_전신_쪼그려앉기_실물가능"
  "v1arm_wrist_strong 1 realgain full_v1armwrist_deep_take2 6_v1arm_전신_깊은쪼그려앉기_토크2배"
)
for g in "${JOBS[@]}"; do
  read -r robot full tag motion folder <<<"$g"
  body=$([[ $full == 1 ]] && echo full || echo upper)
  ck="$LOGS/${body}_${robot}_beyondmimic"
  echo "$(date +%F_%T) waiting for $folder"
  until ls $ck/*${tag}*/model_2999.pt >/dev/null 2>&1; do sleep 120; done
  fl=(); [[ $full == 1 ]] && fl=(--full)
  echo "$(date +%F_%T) eval $folder"
  MUJOCO_GL=egl flock /tmp/gpu0.lock $E --motion "$D/$motion.npz" --out "$OUT/$folder" \
    --robot "$robot" "${fl[@]}" --run-name "$tag" --video > "$ROOT/logs/eval_$folder.log" 2>&1
  rc=$?
  systemd-run --user --wait --quiet -p MemoryMax=5G -p MemorySwapMax=0 \
    --working-directory="$HOME/mjlab" -E PATH="$PATH" \
    $HOME/.local/bin/uv run python "$ROOT/tools/eval_imitation.py" --compose-only \
    --out "$OUT/$folder" >> "$ROOT/logs/eval_$folder.log" 2>&1
  rc2=$?
  [[ $rc2 == 0 ]] && rm -rf "$OUT/$folder/_frames"
  echo "$(date +%F_%T) done $folder eval=$rc video=$rc2"
done
