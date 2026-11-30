#!/usr/bin/env bash
# Run mjlab training detached from the terminal, one GPU job at a time.
#
#   tools/train_bg.sh <run-name> <motion.npz> [extra mjlab train args...]
#   tools/train_bg.sh --resume <run-dir-name> <motion.npz> [extra args...]
#   TASK=Mjlab-Imitation-Upper-BHL-AMP ITERS=6000 tools/train_bg.sh ...  (other task)
#
# - systemd --user unit "mjlab-<run-name>": survives closing the terminal / Claude session
#   (not a reboot; resume from the last model_N.pt with --resume).
# - flock on /tmp/gpu0.lock: a second job waits instead of fighting for the 8 GB GPU.
#   Other GPU users (Isaac Sim etc.) don't take this lock, so the script also refuses to
#   start if another process already holds > MIN_FREE_MB of GPU memory.
# Watch:  journalctl --user -fu mjlab-<run-name>     Stop:  systemctl --user stop mjlab-<run-name>
set -euo pipefail

MJLAB=${MJLAB:-$HOME/mjlab}
NUM_ENVS=${NUM_ENVS:-4096}
ITERS=${ITERS:-10000}
TASK=${TASK:-Mjlab-Tracking-Flat-BHL}
MIN_FREE_MB=${MIN_FREE_MB:-6000}
LOGDIR="$(cd "$(dirname "$0")/.." && pwd)/logs"

resume=()
if [[ ${1:-} == --resume ]]; then
  shift
  resume=(--agent.resume True --agent.load-run "$1")
fi
[[ $# -ge 2 ]] || { sed -n 2,6p "$0"; exit 2; }
name=$1 motion=$(realpath "$2"); shift 2
unit="mjlab-${name//[^A-Za-z0-9_-]/_}"

free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
if (( free < MIN_FREE_MB )); then
  echo "GPU free ${free} MB < ${MIN_FREE_MB} MB — someone else is using it:" >&2
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv >&2
  exit 1
fi
if systemctl --user is-active --quiet "$unit"; then
  echo "$unit already running" >&2; exit 1
fi

mkdir -p "$LOGDIR"
systemd-run --user --unit="$unit" --collect \
  --working-directory="$MJLAB" \
  -p StandardOutput="append:$LOGDIR/$name.log" -p StandardError="append:$LOGDIR/$name.log" \
  flock /tmp/gpu0.lock \
  "$HOME/.local/bin/uv" run train "$TASK" \
    --env.commands.motion.motion-file "$motion" \
    --env.scene.num-envs "$NUM_ENVS" --agent.max-iterations "$ITERS" \
    --agent.logger tensorboard --agent.run-name "$name" "${resume[@]}" "$@"

echo "started $unit → $LOGDIR/$name.log"
echo "  journalctl --user -fu $unit   |   systemctl --user stop $unit"
