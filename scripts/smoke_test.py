from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lfr_detr.ultralytics_patch import build_model


def describe(value: Any) -> Any:
    if torch.is_tensor(value):
        return tuple(value.shape)
    if isinstance(value, (list, tuple)):
        return [describe(item) for item in value]
    if isinstance(value, dict):
        return {key: describe(item) for key, item in value.items()}
    return type(value).__name__


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and run one forward pass for the ported LFR-DETR model.")
    parser.add_argument("--cfg", default="configs/LFR_DETR.yaml")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--nc", type=int, default=None)
    args = parser.parse_args()

    cfg = Path(args.cfg)
    if not cfg.is_absolute():
        cfg = ROOT / cfg

    model = build_model(cfg, nc=args.nc, verbose=True).eval()
    x = torch.zeros(args.batch, 3, args.imgsz, args.imgsz)
    with torch.no_grad():
        y = model(x)
    print("forward ok")
    print(describe(y))


if __name__ == "__main__":
    main()
