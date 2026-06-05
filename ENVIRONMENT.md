# Environment

The experiments reported for LFR-DETR used the following reference
environment:

```text
CPU:         Intel Core i9-13900K, 24 cores / 32 threads
Memory:      32 GB
GPU:         NVIDIA RTX 4090
Python:      3.10
PyTorch:     1.13
CUDA:        12.1
```

The repository scripts are intended to run with Python 3.10 and an
RT-DETR-capable Ultralytics release.

## Training Hyperparameters

| Hyperparameter | Setting |
| --- | --- |
| Optimizer | AdamW |
| Image size | 640 x 640 |
| Epochs | 150 |
| Batch size | 8 |
| Workers | 2 |
| Initial learning rate | 0.0001 |
| Weight decay | 0.0001 |

## Install

Create and activate a virtual environment, then install dependencies.

Install PyTorch and TorchVision first, then install the remaining packages.
The reference experiments used PyTorch 1.13 on a CUDA 12.1 system.

```bash
pip install torch==1.13.1 torchvision==0.14.1
pip install -r requirements.txt
pip install -e .
```

If your platform requires a specific CUDA wheel, install the PyTorch and
TorchVision build that matches your machine first, then install the remaining
packages from `requirements.txt`.

## Script Dependencies

The main training and evaluation workflow uses Ultralytics, PyTorch, TorchVision, NumPy, PyYAML, OpenCV, Pillow, PrettyTable, and tqdm.

Additional scripts require:

- `get_COCO_metrice.py`: `pycocotools`, `tidecv`
- `heatmap.py`: `grad-cam`, `matplotlib`

## Notes

Ultralytics may download a small official YOLO checkpoint when `amp=True` to run its automatic mixed precision check. This file is not part of LFR-DETR and is ignored by `.gitignore`.
