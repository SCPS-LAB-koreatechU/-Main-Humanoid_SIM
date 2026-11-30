#!/usr/bin/env bash
# Sequential mjlab training queue (GPU lock shared with train_bg.sh).
#   queue file: one job per line "TASK MOTION_NPZ RUN_NAME [ITERS [NUM_ENVS]]"; lines are
#   popped from the top, so jobs can be added / reordered while it runs.
#   start:  systemd-run --user --unit=mjlab-queue tools/train_queue.sh
#   watch:  tail -f logs/queue.log      stop: systemctl --user stop mjlab-queue
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
Q=${QUEUE:-$ROOT/logs/queue.txt}
MJLAB=${MJLAB:-$HOME/mjlab}
cd "$MJLAB"
while true; do
  line=$(grep -v '^\s*\(#\|$\)' "$Q" | head -1)
  [[ -z $line ]] && { echo "$(date +%F_%T) queue empty"; break; }
  # pop it
  python3 - "$Q" "$line" <<'PY'
import sys; p, l = sys.argv[1:]; ls = open(p).read().splitlines()
ls.remove(l); open(p, "w").write("\n".join(ls) + ("\n" if ls else ""))
PY
  read -r task motion run iters envs <<<"$line"
  iters=${iters:-3000}; envs=${envs:-2048}
  echo "$(date +%F_%T) start $run ($task, $iters it)"
  MUJOCO_GL=egl flock /tmp/gpu0.lock "$HOME/.local/bin/uv" run train "$task" \
    --env.commands.motion.motion-file "$motion" --env.scene.num-envs "$envs" \
    --agent.max-iterations "$iters" --agent.logger tensorboard \
    --agent.run-name "$run" > "$ROOT/logs/$run.log" 2>&1
  rc=$?
  echo "$(date +%F_%T) end $run exit $rc last: $(grep -a 'Learning iteration' "$ROOT/logs/$run.log" | tail -1 | tr -s ' ')"
done
