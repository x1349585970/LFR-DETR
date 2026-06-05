from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import EigenCAM, EigenGradCAM, GradCAM, GradCAMPlusPlus, HiResCAM, LayerCAM, RandomCAM, XGradCAM
from pytorch_grad_cam.utils.image import scale_cam_image, show_cam_on_image
from tqdm import trange
from ultralytics.nn.tasks import attempt_load_weights
from ultralytics.utils.ops import xywh2xyxy

from lfr_detr import patch_ultralytics


CAM_METHODS = {
    "GradCAM": GradCAM,
    "GradCAMPlusPlus": GradCAMPlusPlus,
    "XGradCAM": XGradCAM,
    "EigenCAM": EigenCAM,
    "HiResCAM": HiResCAM,
    "LayerCAM": LayerCAM,
    "RandomCAM": RandomCAM,
    "EigenGradCAM": EigenGradCAM,
}


def letterbox(im, new_shape=(640, 640), color=(114, 114, 114), scale_fill=True):
    shape = im.shape[:2]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    if scale_fill:
        resized = cv2.resize(im, (new_shape[1], new_shape[0]), interpolation=cv2.INTER_LINEAR)
        return resized

    ratio = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = int(round(shape[1] * ratio)), int(round(shape[0] * ratio))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    dw /= 2
    dh /= 2
    im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    return cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)


class ActivationsAndGradients:
    def __init__(self, model, target_layers):
        self.model = model
        self.gradients = []
        self.activations = []
        self.handles = []
        for target_layer in target_layers:
            self.handles.append(target_layer.register_forward_hook(self.save_activation))
            self.handles.append(target_layer.register_forward_hook(self.save_gradient))

    def save_activation(self, _module, _input, output):
        self.activations.append(output.cpu().detach())

    def save_gradient(self, _module, _input, output):
        if not hasattr(output, "requires_grad") or not output.requires_grad:
            return

        def store_grad(grad):
            self.gradients = [grad.cpu().detach()] + self.gradients

        output.register_hook(store_grad)

    @staticmethod
    def post_process(result):
        logits = result[:, 4:]
        boxes = result[:, :4]
        _, indices = torch.sort(logits.max(1)[0], descending=True)
        return logits[indices], boxes[indices]

    def __call__(self, x):
        self.gradients = []
        self.activations = []
        model_output = self.model(x)
        predictions = model_output[0][0] if isinstance(model_output, (list, tuple)) else model_output[0]
        logits, boxes = self.post_process(predictions)
        return [[logits, boxes]]

    def release(self):
        for handle in self.handles:
            handle.remove()


class RTDETRTarget(torch.nn.Module):
    def __init__(self, output_type: str, conf: float, ratio: float) -> None:
        super().__init__()
        self.output_type = output_type
        self.conf = conf
        self.ratio = ratio

    def forward(self, data):
        logits, boxes = data
        target_terms = []
        for i in trange(int(logits.size(0) * self.ratio), leave=False):
            if float(logits[i].max()) < self.conf:
                break
            if self.output_type in {"class", "all"}:
                target_terms.append(logits[i].max())
            if self.output_type in {"box", "all"}:
                target_terms.extend(boxes[i, j] for j in range(4))
        return sum(target_terms) if target_terms else logits.sum() * 0.0


class RTDETRHeatmap:
    def __init__(
        self,
        weights: str,
        device: str,
        method: str,
        layers: list[int],
        backward_type: str,
        conf_threshold: float,
        ratio: float,
        show_box: bool,
        renormalize: bool,
        imgsz: int,
    ):
        patch_ultralytics()
        self.device = torch.device(device)
        self.model = attempt_load_weights(weights, self.device)
        self.model.eval()
        self.model_names = self.model.names
        for parameter in self.model.parameters():
            parameter.requires_grad_(True)

        target_layers = [self.model.model[layer] for layer in layers]
        self.target = RTDETRTarget(backward_type, conf_threshold, ratio)
        self.method = CAM_METHODS[method](self.model, target_layers)
        self.method.activations_and_grads = ActivationsAndGradients(self.model, target_layers)
        self.colors = np.random.default_rng(0).uniform(0, 255, size=(len(self.model_names), 3)).astype(np.int64)
        self.conf_threshold = conf_threshold
        self.show_box = show_box
        self.renormalize = renormalize
        self.imgsz = imgsz

    def post_process(self, result, shape):
        logits = result[:, 4:]
        boxes = result[:, :4]
        score, _ = logits.max(1, keepdim=True)
        keep = (score > self.conf_threshold).squeeze()
        logits, boxes = logits[keep], boxes[keep]

        h, w = shape
        boxes = xywh2xyxy(boxes)
        boxes[:, [0, 2]] *= w
        boxes[:, [1, 3]] *= h
        return torch.cat([boxes, logits], dim=1)

    def draw_detection(self, box, color, label, img):
        xmin, ymin, xmax, ymax = map(int, box)
        cv2.rectangle(img, (xmin, ymin), (xmax, ymax), tuple(int(x) for x in color), 2)
        cv2.putText(img, label, (xmin, ymin - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, tuple(int(x) for x in color), 2)
        return img

    @staticmethod
    def renormalize_cam_in_boxes(boxes, image_float_np, grayscale_cam):
        renormalized_cam = np.zeros(grayscale_cam.shape, dtype=np.float32)
        for x1, y1, x2, y2 in boxes:
            x1, y1 = max(x1, 0), max(y1, 0)
            x2, y2 = min(grayscale_cam.shape[1] - 1, x2), min(grayscale_cam.shape[0] - 1, y2)
            renormalized_cam[y1:y2, x1:x2] = scale_cam_image(grayscale_cam[y1:y2, x1:x2].copy())
        renormalized_cam = scale_cam_image(renormalized_cam)
        return show_cam_on_image(image_float_np, renormalized_cam, use_rgb=True)

    def process(self, image_path: Path, save_path: Path):
        bgr = cv2.imread(str(image_path))
        if bgr is None:
            print(f"Skipping unreadable image: {image_path}")
            return

        ori_h, ori_w = bgr.shape[:2]
        img = letterbox(bgr, new_shape=(self.imgsz, self.imgsz), scale_fill=True)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        image_float = np.float32(img) / 255.0
        tensor = torch.from_numpy(np.transpose(image_float, axes=[2, 0, 1])).unsqueeze(0).to(self.device)

        grayscale_cam = self.method(tensor, [self.target])[0]
        cam_image = show_cam_on_image(image_float, grayscale_cam, use_rgb=True)

        pred = self.model(tensor)[0][0]
        pred = self.post_process(pred, image_float.shape[:2])
        if self.renormalize:
            boxes = pred[:, :4].cpu().detach().numpy().astype(np.int32)
            cam_image = self.renormalize_cam_in_boxes(boxes, image_float, grayscale_cam)

        if self.show_box:
            for row in pred:
                data = row.cpu().detach().numpy()
                cls_idx = int(data[4:].argmax())
                score = float(data[4:].max())
                label = f"{self.model_names[cls_idx]} {score:.2f}"
                cam_image = self.draw_detection(data[:4], self.colors[cls_idx], label, cam_image)

        cam_image = cv2.resize(cam_image, (ori_w, ori_h))
        Image.fromarray(cam_image).save(save_path)

    def __call__(self, source: str, output: str):
        source_path = Path(source)
        output_path = Path(output)
        if output_path.exists():
            shutil.rmtree(output_path)
        output_path.mkdir(parents=True, exist_ok=True)

        if source_path.is_dir():
            image_paths = sorted(p for p in source_path.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
            for image_path in image_paths:
                self.process(image_path, output_path / image_path.name)
        else:
            self.process(source_path, output_path / "result.png")


def parse_layers(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate LFR-DETR Grad-CAM heatmaps.")
    parser.add_argument("--weights", required=True, help="Path to a trained checkpoint.")
    parser.add_argument("--source", required=True, help="Image path or image directory.")
    parser.add_argument("--output", default="runs/heatmap/LFR-DETR")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--method", default="GradCAMPlusPlus", choices=sorted(CAM_METHODS))
    parser.add_argument("--layers", default="26", help="Comma-separated model layer indices.")
    parser.add_argument("--backward-type", default="all", choices=["class", "box", "all"])
    parser.add_argument("--conf-threshold", type=float, default=0.25)
    parser.add_argument("--ratio", type=float, default=1.0)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--hide-box", action="store_true")
    parser.add_argument("--no-renormalize", action="store_true")
    args = parser.parse_args()

    heatmap = RTDETRHeatmap(
        weights=args.weights,
        device=args.device,
        method=args.method,
        layers=parse_layers(args.layers),
        backward_type=args.backward_type,
        conf_threshold=args.conf_threshold,
        ratio=args.ratio,
        show_box=not args.hide_box,
        renormalize=not args.no_renormalize,
        imgsz=args.imgsz,
    )
    heatmap(args.source, args.output)


if __name__ == "__main__":
    main()
