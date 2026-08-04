#!/usr/bin/env bash
# Launch YOLO clean train fully detached from the calling terminal.
# Usage (system terminal OK; also works from here once GPU is up):
#   bash scripts/05_test/launch_yolo_b1c_clean_train.sh
set -euo pipefail

ROOT=/home/shennanfeng/Desktop/3D-vision_project
OUT="$ROOT/data/04_train/yolo_action4_b1c_mix_clean"
LOG="$OUT/train_log.txt"
PIDF="$OUT/train.pid"
RUNNER="$ROOT/scripts/05_test/train_yolo_b1c_clean_detached.sh"

mkdir -p "$OUT"

if ! nvidia-smi &>/dev/null; then
  echo "ERROR: nvidia-smi failed. GPU may be down after sleep/suspend."
  echo "Fix: reboot (most reliable), then re-run this launcher."
  exit 1
fi

# Refuse if a real train python is already alive (avoid matching this shell/pgrep).
alive=0
if [[ -f "$PIDF" ]]; then
  old=$(cat "$PIDF" || true)
  if [[ -n "${old:-}" ]] && kill -0 "$old" 2>/dev/null; then
    cmd=$(ps -p "$old" -o args= 2>/dev/null || true)
    if [[ "$cmd" == *yolo* || "$cmd" == *ultralytics* || "$cmd" == *train_yolo_b1c_clean* ]]; then
      echo "Already running: pid=$old  ($cmd)"
      echo "  log=$LOG"
      exit 0
    fi
  fi
fi
# Extra: any hccepose python holding this run name
while read -r pid; do
  [[ -z "$pid" ]] && continue
  args=$(tr '\0' ' ' <"/proc/$pid/cmdline" 2>/dev/null || true)
  if [[ "$args" == *yolo_action4_b1c_mix_clean* && "$args" == *detect* ]]; then
    echo "Already running: pid=$pid"
    echo "  $args"
    alive=1
  fi
done < <(pgrep -f 'miniconda3/envs/hccepose/bin/python' || true)
if [[ "$alive" -eq 1 ]]; then
  exit 0
fi

if [[ -f "$LOG" ]]; then
  mv -f "$LOG" "${LOG}.bak.$(date +%Y%m%d_%H%M%S)"
fi

chmod +x "$RUNNER"

# New session + nohup: survives closing the terminal.
# Write the runner PID; after exec it becomes the yolo/python process.
setsid bash -c "
  cd '$ROOT'
  nohup bash '$RUNNER' > '$LOG' 2>&1 &
  echo \$! > '$PIDF'
  disown \$! 2>/dev/null || true
" </dev/null >/dev/null 2>&1

sleep 2
PID=$(cat "$PIDF" 2>/dev/null || true)
if [[ -n "${PID:-}" ]] && kill -0 "$PID" 2>/dev/null; then
  echo "Started OK: pid=$PID"
  echo "  log:     $LOG"
  echo "  weights: $OUT/weights/"
  echo "  watch:   tail -f $LOG"
  echo "  status:  nvidia-smi ; ls -lh $OUT/weights/"
else
  echo "FAILED to start. Last log lines:"
  tail -n 50 "$LOG" 2>/dev/null || true
  exit 1
fi
