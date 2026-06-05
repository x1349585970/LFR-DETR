#!/usr/bin/env bash
set -euo pipefail

DATA="${1:?Usage: scripts/reproduce_train.sh DATA_YAML [DEVICE] [EPOCHS] [IMGSZ] [BATCH] [WORKERS] [NAME] [OPTIMIZER] [LR0] [WEIGHT_DECAY]}"
DEVICE="${2:-0}"
EPOCHS="${3:-150}"
IMGSZ="${4:-640}"
BATCH="${5:-8}"
WORKERS="${6:-2}"
NAME="${7:-LFR-DETR}"
OPTIMIZER="${8:-AdamW}"
LR0="${9:-0.0001}"
WEIGHT_DECAY="${10:-0.0001}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="$ROOT/.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  PYTHON="python"
fi

"$PYTHON" "$ROOT/train.py" \
  --cfg "$ROOT/configs/LFR_DETR.yaml" \
  --data "$DATA" \
  --epochs "$EPOCHS" \
  --imgsz "$IMGSZ" \
  --batch "$BATCH" \
  --workers "$WORKERS" \
  --optimizer "$OPTIMIZER" \
  --lr0 "$LR0" \
  --weight-decay "$WEIGHT_DECAY" \
  --device "$DEVICE" \
  --project "$ROOT/runs/train" \
  --name "$NAME"
