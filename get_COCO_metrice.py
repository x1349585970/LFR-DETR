from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute COCO AP metrics and optional TIDE error analysis.")
    parser.add_argument("--anno-json", required=True, help="COCO-format ground-truth annotation JSON.")
    parser.add_argument("--pred-json", required=True, help="COCO-format prediction JSON.")
    parser.add_argument("--out-dir", default="runs/coco_metrics", help="Directory for TIDE plots.")
    parser.add_argument("--no-tide", action="store_true", help="Skip TIDE analysis.")
    return parser.parse_args()


def filter_predictions_to_annotations(coco, pred_json: str | Path) -> list[dict]:
    with Path(pred_json).open("r", encoding="utf-8") as handle:
        predictions = json.load(handle)

    gt_img_ids = set(coco.getImgIds())
    filtered_predictions = [pred for pred in predictions if pred["image_id"] in gt_img_ids]
    dropped_count = len(predictions) - len(filtered_predictions)
    if dropped_count:
        print(f"Warning: filtered {dropped_count} predictions whose image_id is absent from annotations.")
    return filtered_predictions


def coco_results_to_tide_data(predictions: list[dict], name: str = "predictions"):
    from tidecv.data import Data

    data = Data(name)
    for pred in predictions:
        data.add_detection(
            pred["image_id"],
            pred["category_id"],
            pred["score"],
            pred.get("bbox"),
            pred.get("segmentation"),
        )
    return data


def main() -> None:
    args = parse_args()

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    coco = COCO(args.anno_json)
    predictions = filter_predictions_to_annotations(coco, args.pred_json)
    coco_dt = coco.loadRes(predictions)

    evaluator = COCOeval(coco, coco_dt, "bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    if args.no_tide:
        return

    from tidecv import TIDE, datasets

    tide = TIDE()
    tide.evaluate_range(datasets.COCO(args.anno_json), coco_results_to_tide_data(predictions), mode=TIDE.BOX)
    tide.summarize()
    tide.plot(out_dir=args.out_dir)


if __name__ == "__main__":
    main()
