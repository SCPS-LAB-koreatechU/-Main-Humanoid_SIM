#!/usr/bin/env bash
# Local: wait for the lab64 eval of <out-folder-name>, fetch it, render with the CAD model
# (tools/render_cad.py) and compose compare_grid.mp4.   fetch_render.sh <out-folder-name>
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NAME=$1; OUT=$HOME/Desktop/모방학습_비교/$NAME
until ssh -o BatchMode=yes lab64 "grep -q 'eval done $NAME' /mnt/disks/ssd3/chanwoo/runs/eval_driver_$NAME.log" 2>/dev/null; do sleep 120; done
mkdir -p "$OUT"; rsync -a "lab64:/mnt/disks/ssd3/chanwoo/runs/eval_out/$NAME/" "$OUT/"
cd "$ROOT"; MUJOCO_GL=egl python3 tools/render_cad.py --out "$OUT" > "logs/render_$NAME.log" 2>&1
cd "$HOME/mjlab"
systemd-run --user --wait --quiet -p MemoryMax=5G -p MemorySwapMax=0 --working-directory="$HOME/mjlab" -E PATH="$PATH" \
  $HOME/.local/bin/uv run python "$ROOT/tools/eval_imitation.py" --compose-only --out "$OUT" >> "$ROOT/logs/render_$NAME.log" 2>&1
rc=$?; [[ $rc == 0 ]] && rm -rf "${OUT:?}/_frames"
echo "$(date +%F_%T) done $NAME rc=$rc"
