from __future__ import annotations

import argparse
from pathlib import Path

from lfr_detr import patch_ultralytics


def parse_resume(value):
    if value is None:
        return None
    if isinstance(value, str) and value.lower() in {"true", "yes", "1"}:
        return True
    if isinstance(value, str) and value.lower() in {"false", "no", "0"}:
        return False
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LFR-DETR.")
    parser.add_argument("--cfg", default="configs/LFR_DETR.yaml")
    parser.add_argument("--data", required=True, help="Dataset yaml, e.g. data/coco.yaml or your custom dataset yaml.")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--cache", action="store_true", help="Cache images for faster training.")
    parser.add_argument("--device", default=None)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--optimizer", default="AdamW")
    parser.add_argument("--lr0", type=float, default=0.0001, help="Initial learning rate.")
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--project", default="runs/train")
    parser.add_argument("--name", default="LFR-DETR")
    parser.add_argument("--resume", nargs="?", const=True, default=None, type=parse_resume, help="Resume from last run or a checkpoint path.")
    parser.add_argument("--pretrained", default=None, help="Optional checkpoint path loaded before training.")
    parser.add_argument("--patience", type=int, default=None)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    cfg = Path(args.cfg)
    if not cfg.is_absolute():
        cfg = root / cfg
    project = Path(args.project)
    if not project.is_absolute():
        project = root / project

    patch_ultralytics()
    from ultralytics import RTDETR

    model = RTDETR(str(cfg))
    if args.pretrained:
        model.load(args.pretrained)

    train_kwargs = {
        "data": args.data,
        "cache": args.cache,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "workers": args.workers,
        "optimizer": args.optimizer,
        "lr0": args.lr0,
        "weight_decay": args.weight_decay,
        "project": str(project),
        "name": args.name,
    }
    if args.device is not None:
        train_kwargs["device"] = args.device
    if args.resume is not None:
        train_kwargs["resume"] = args.resume
    if args.patience is not None:
        train_kwargs["patience"] = args.patience
    model.train(**train_kwargs)


if __name__ == "__main__":
    main()
