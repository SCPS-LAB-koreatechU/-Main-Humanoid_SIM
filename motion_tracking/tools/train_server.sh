#!/usr/bin/env bash
# Lab A100 server (lab64, shared account miruware): mjlab training in its own tmux session on one GPU.
#
#   tools/train_server.sh <gpu> <run-name> <motion.npz> [extra mjlab train args...]
#   tools/train_server.sh <gpu> --resume <run-dir-name> <motion.npz> [extra args...]
#
# - Everything stays under /mnt/disks/ssd3/chanwoo (env.sh redirects uv/torch/warp caches).
# - Refuses to start if anything is already running on that GPU (another person's job).
# - tmux session "chanwoo-<run-name>": other users can see whose job it is. Never touch others' sessions.
# Watch: tmux attach -t chanwoo-<run-name>  (detach: Ctrl-b d)   |   tail -f $CW/runs/<run-name>.log
# Stop:  tmux send-keys -t chanwoo-<run-name> C-c
set -euo pipefail
source /mnt/disks/ssd3/chanwoo/env.sh

NUM_ENVS=${NUM_ENVS:-4096}
ITERS=${ITERS:-10000}
MJLAB=$CW/src/mjlab

[[ $# -ge 3 ]] || { sed -n 2,6p "$0"; exit 2; }
gpu=$1; shift
resume=()
if [[ $1 == --resume ]]; then
  shift; resume=(--agent.resume True --agent.load-run "$1")
fi
name=$1 motion=$(realpath "$2"); shift 2
sess="chanwoo-${name//[^A-Za-z0-9_-]/_}"

uuid=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v g="$gpu" '$1==g{print $2}')
[[ -n $uuid ]] || { echo "no GPU $gpu" >&2; exit 1; }
# Capture first: `nvidia-smi | grep -q` under pipefail fails on SIGPIPE and reads as "free".
apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)
if [[ $apps == *"$uuid"* ]]; then
  echo "GPU $gpu is in use — pick another one:" >&2
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv >&2
  exit 1
fi
tmux has-session -t "$sess" 2>/dev/null && { echo "$sess already exists" >&2; exit 1; }

[[ ${DRY_RUN:-0} == 1 ]] && { echo "DRY_RUN: GPU $gpu free, would start $sess"; exit 0; }

log=$CW/runs/$name.log
cmd=(uv run train Mjlab-Tracking-Flat-BHL
  --env.commands.motion.motion-file "$motion"
  --env.scene.num-envs "$NUM_ENVS" --agent.max-iterations "$ITERS"
  --agent.logger tensorboard --agent.run-name "$name" "${resume[@]}" "$@")
tmux new-session -d -s "$sess" -c "$MJLAB" \
  "source $CW/env.sh; export CUDA_VISIBLE_DEVICES=$gpu; $(printf '%q ' "${cmd[@]}") 2>&1 | tee -a $log"

echo "started $sess on GPU $gpu → $log  (results: $MJLAB/logs/rsl_rl/bhl_tracking/)"
