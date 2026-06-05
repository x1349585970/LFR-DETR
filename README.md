# LFR-DETR

LFR-DETR is an RT-DETR-based object detector with four custom components:

- `HFABlock`: Hybrid Frequency Attention Block
- `BPGSB`: Bi-Path Group Shuffle Block
- `MBRConv`: Multi-Branch Re-parameterizable Convolution
- `SQAL`: Scale and Quality Adaptive Loss

This repository contains the reference implementation associated with the manuscript submitted to *The Visual Computer*. See `MANUSCRIPT.md` for the relationship between this codebase and the manuscript.

The repository intentionally excludes private datasets, trained checkpoints, training outputs, IDE metadata, and unrelated experiment modules.

## Environment

The reference environment is documented in `ENVIRONMENT.md` and `environment.yml`.

```text
CPU:         Intel Core i9-13900K, 24 cores / 32 threads
Memory:      32 GB
GPU:         NVIDIA RTX 4090
Python:      3.10
PyTorch:     1.13
CUDA:        12.1
```

Install with pip:

```bash
pip install -r requirements.txt
pip install -e .
```

If your CUDA version differs, install the matching PyTorch and TorchVision wheels first, then install the remaining dependencies.

## Quick Check

Run one forward pass to verify that the model can be built:

```bash
python scripts/smoke_test.py --imgsz 640 --nc 80
```

Expected result:

```text
forward ok
```

## Dataset

Training and evaluation use the standard Ultralytics detection dataset YAML format. A template is provided at `configs/dataset_example.yaml`.

```yaml
path: /path/to/dataset
train: images/train
val: images/val
test: images/test

names:
  0: class_0
  1: class_1
```

YOLO-format labels should be placed under matching `labels/train`, `labels/val`, and optional `labels/test` directories.

## Training

Train from scratch:

```bash
python train.py --data path/to/data.yaml --epochs 150 --imgsz 640 --batch 8 --device 0 --workers 2 --optimizer AdamW --lr0 0.0001 --weight-decay 0.0001 --name LFR-DETR
```

Use the reproduction launcher on Linux/macOS:

```bash
bash scripts/reproduce_train.sh path/to/data.yaml 0 150 640 8 2 LFR-DETR AdamW 0.0001 0.0001
```

Use the reproduction launcher on Windows PowerShell:

```powershell
.\scripts\reproduce_train.ps1 -Data path\to\data.yaml -Device 0 -Epochs 150 -ImgSize 640 -Batch 8 -Workers 2 -Optimizer AdamW -LearningRate 0.0001 -WeightDecay 0.0001 -Name LFR-DETR
```

Reference training hyperparameters:

| Hyperparameter | Setting |
| --- | --- |
| Optimizer | AdamW |
| Image size | 640 x 640 |
| Epochs | 150 |
| Batch size | 8 |
| Workers | 2 |
| Initial learning rate | 0.0001 |
| Weight decay | 0.0001 |

Load a pretrained checkpoint before training:

```bash
python train.py --data path/to/data.yaml --pretrained path/to/checkpoint.pt
```

Resume training:

```bash
python train.py --data path/to/data.yaml --resume path/to/last.pt
```

## Validation And Testing

Evaluate a trained checkpoint on the validation split:

```bash
python val.py --weights runs/train/LFR-DETR/weights/best.pt --data path/to/data.yaml --split val --imgsz 640 --batch 8 --device 0
```

Evaluate on the test split:

```bash
python val.py --weights runs/train/LFR-DETR/weights/best.pt --data path/to/data.yaml --split test --imgsz 640 --batch 8 --device 0
```

Save COCO-style prediction JSON for COCO metric scripts:

```bash
python val.py --weights runs/train/LFR-DETR/weights/best.pt --data path/to/data.yaml --split test --save-json
```

`val.py` writes a compact metric summary to `paper_data.txt` inside the validation run directory.

## Inference

Run inference on an image, video, folder, URL, or camera source:

```bash
python detect.py --weights runs/train/LFR-DETR/weights/best.pt --source path/to/images --conf 0.25 --device 0
```

Save prediction labels and confidence scores:

```bash
python detect.py --weights runs/train/LFR-DETR/weights/best.pt --source path/to/images --save-txt --save-conf
```

Prediction visualizations are saved under `runs/predict/` by default.

## Heatmaps

Generate Grad-CAM heatmaps:

```bash
python heatmap.py --weights runs/train/LFR-DETR/weights/best.pt --source path/to/images --output runs/heatmap/LFR-DETR --device cuda:0 --method GradCAMPlusPlus --layers 26
```

Useful options:

```bash
python heatmap.py --weights runs/train/LFR-DETR/weights/best.pt --source path/to/image.jpg --layers 15,20,23,26 --backward-type all --conf-threshold 0.25
```

Heatmap outputs are saved to the directory passed by `--output`.

## COCO Metrics

When COCO-format ground truth and predictions are available, compute COCO AP and optional TIDE analysis:

```bash
python get_COCO_metrice.py --anno-json path/to/annotations.json --pred-json path/to/predictions.json --out-dir runs/coco_metrics
```

Skip TIDE if only COCO AP is needed:

```bash
python get_COCO_metrice.py --anno-json path/to/annotations.json --pred-json path/to/predictions.json --no-tide
```

## Visualization Outputs

Ultralytics saves common visualizations in the selected run directory, including:

- training batches: `train_batch*.jpg`
- validation labels and predictions: `val_batch*_labels.jpg`, `val_batch*_pred.jpg`
- PR, P, R, and F1 curves
- confusion matrices
- `results.csv` and `results.png`

Inference outputs are saved under `runs/predict/`, validation outputs under `runs/val/`, and heatmaps under the path passed to `heatmap.py --output`.

## Repository Layout

```text
configs/LFR_DETR.yaml           LFR-DETR model config
configs/dataset_example.yaml    dataset config template
lfr_detr/custom_modules.py      HFABlock, BPGSB, MBRConv
lfr_detr/sqal.py                SQAL loss and RT-DETR criterion wrapper
lfr_detr/ultralytics_patch.py   Ultralytics parser and criterion patch
train.py                        training entry point
val.py                          validation and test entry point
detect.py                       inference entry point
heatmap.py                      Grad-CAM heatmap generation
get_COCO_metrice.py             COCO AP and TIDE metric script
scripts/smoke_test.py           model build and forward-pass check
scripts/reproduce_train.*       reproducible training launchers
ENVIRONMENT.md                  tested environment details
environment.yml                 environment specification
MANUSCRIPT.md                   manuscript relationship statement
```

## Notes

LFR-DETR is implemented as a minimal add-on over Ultralytics RT-DETR. Always call `patch_ultralytics()` before constructing the model programmatically, or use the provided scripts, which already do this for you.

Ultralytics may download a small official YOLO checkpoint when `amp=True` to run its automatic mixed precision check. This file is not part of LFR-DETR and is ignored by `.gitignore`.

## License

This repository is released under AGPL-3.0-or-later. It depends on and adapts Ultralytics RT-DETR components, which are distributed under AGPL-3.0.
