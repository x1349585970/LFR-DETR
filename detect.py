from __future__ import annotations

import argparse
from pathlib import Path

from lfr_detr import patch_ultralytics


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LFR-DETR inference and save visualized predictions.")
    parser.add_argument("--weights", required=True, help="Path to a trained checkpoint.")
    parser.add_argument("--source", required=True, help="Image, video, folder, URL, or camera source.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default=None)
    parser.add_argument("--project", default="runs/predict")
    parser.add_argument("--name", default="LFR-DETR")
    parser.add_argument("--save-txt", action="store_true", help="Save YOLO-format prediction txt files.")
    parser.add_argument("--save-conf", action="store_true", help="Save confidence values in txt labels.")
    parser.add_argument("--save-crop", action="store_true", help="Save cropped detections.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    project = Path(args.project)
    if not project.is_absolute():
        project = root / project

    patch_ultralytics()
    from ultralytics import RTDETR

    model = RTDETR(args.weights)
    predict_kwargs = {
        "source": args.source,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "project": str(project),
        "name": args.name,
        "save": True,
        "save_txt": args.save_txt,
        "save_conf": args.save_conf,
        "save_crop": args.save_crop,
    }
    if args.device is not None:
        predict_kwargs["device"] = args.device

    model.predict(**predict_kwargs)


if __name__ == "__main__":
    main()
