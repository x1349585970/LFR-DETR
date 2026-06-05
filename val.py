from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
from prettytable import PrettyTable

from lfr_detr import patch_ultralytics


def get_weight_size(path: str | Path) -> str:
    return f"{os.stat(path).st_size / 1024 / 1024:.1f} MB"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate LFR-DETR and export a compact metric summary.")
    parser.add_argument("--weights", required=True, help="Path to a trained checkpoint.")
    parser.add_argument("--data", required=True, help="Dataset YAML in Ultralytics detection format.")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default=None)
    parser.add_argument("--project", default="runs/val")
    parser.add_argument("--name", default="LFR-DETR")
    parser.add_argument("--save-json", action="store_true", help="Save COCO-style predictions for COCO evaluation.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    project = Path(args.project)
    if not project.is_absolute():
        project = root / project

    patch_ultralytics()
    from ultralytics import RTDETR
    from ultralytics.utils.torch_utils import model_info

    model = RTDETR(args.weights)
    val_kwargs = {
        "data": args.data,
        "split": args.split,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "project": str(project),
        "name": args.name,
        "save_json": args.save_json,
    }
    if args.device is not None:
        val_kwargs["device"] = args.device

    result = model.val(**val_kwargs)

    if model.task != "detect":
        return

    num_classes = result.box.p.size
    class_names = list(result.names.values())
    preprocess = result.speed["preprocess"]
    inference = result.speed["inference"]
    postprocess = result.speed["postprocess"]
    total_time = preprocess + inference + postprocess
    _, params, _, flops = model_info(model.model)

    model_info_table = PrettyTable()
    model_info_table.title = "Model Info"
    model_info_table.field_names = [
        "GFLOPs",
        "Parameters",
        "Preprocess/Image",
        "Inference/Image",
        "Postprocess/Image",
        "FPS(All)",
        "FPS(Inference)",
        "Checkpoint Size",
    ]
    model_info_table.add_row(
        [
            f"{flops:.1f}",
            f"{params:,}",
            f"{preprocess / 1000:.6f}s",
            f"{inference / 1000:.6f}s",
            f"{postprocess / 1000:.6f}s",
            f"{1000 / total_time:.2f}",
            f"{1000 / inference:.2f}",
            get_weight_size(args.weights),
        ]
    )

    metric_table = PrettyTable()
    metric_table.title = "Detection Metrics"
    metric_table.field_names = ["Class", "Precision", "Recall", "F1", "mAP50", "mAP75", "mAP50-95"]
    for idx in range(num_classes):
        metric_table.add_row(
            [
                class_names[idx],
                f"{result.box.p[idx]:.4f}",
                f"{result.box.r[idx]:.4f}",
                f"{result.box.f1[idx]:.4f}",
                f"{result.box.ap50[idx]:.4f}",
                f"{result.box.all_ap[idx, 5]:.4f}",
                f"{result.box.ap[idx]:.4f}",
            ]
        )
    metric_table.add_row(
        [
            "all",
            f"{result.results_dict['metrics/precision(B)']:.4f}",
            f"{result.results_dict['metrics/recall(B)']:.4f}",
            f"{np.mean(result.box.f1[:num_classes]):.4f}",
            f"{result.results_dict['metrics/mAP50(B)']:.4f}",
            f"{np.mean(result.box.all_ap[:num_classes, 5]):.4f}",
            f"{result.results_dict['metrics/mAP50-95(B)']:.4f}",
        ]
    )

    print(model_info_table)
    print(metric_table)

    output_file = Path(result.save_dir) / "paper_data.txt"
    with output_file.open("w", encoding="utf-8") as handle:
        handle.write(str(model_info_table))
        handle.write("\n")
        handle.write(str(metric_table))
    print(f"Saved metric summary to {output_file}")


if __name__ == "__main__":
    main()
