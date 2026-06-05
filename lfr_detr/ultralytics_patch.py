"""Register the minimal LFR-DETR parser into Ultralytics at runtime."""

from __future__ import annotations

import ast
import contextlib
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import yaml

from ultralytics.nn.modules import AIFI, C2f, Concat, Conv, RTDETRDecoder

from .custom_modules import BPGSB, HFABlock, MBRConv
from .sqal import SQALRTDETRDetectionLoss


def make_divisible(x: float, divisor: int) -> int:
    return int((x + divisor / 2) // divisor * divisor)


def _resolve_module(name: str) -> type[nn.Module]:
    if name.startswith("nn."):
        return getattr(nn, name[3:])
    modules = {
        "Conv": Conv,
        "C2f": C2f,
        "HFABlock": HFABlock,
        "BPGSB": BPGSB,
        "MBRConv": MBRConv,
        "AIFI": AIFI,
        "Concat": Concat,
        "RTDETRDecoder": RTDETRDecoder,
    }
    return modules[name]


def _parse_arg(value: Any, local_vars: Dict[str, Any]) -> Any:
    if not isinstance(value, str):
        return value
    if value in local_vars:
        return local_vars[value]
    if value == "None":
        return None
    with contextlib.suppress(ValueError, SyntaxError):
        return ast.literal_eval(value)
    return value


def parse_lfr_model(model_dict: Dict[str, Any], ch: int = 3, verbose: bool = True, **_: Any) -> Tuple[nn.Sequential, List[int]]:
    """Parse the LFR-DETR YAML into a PyTorch model."""
    max_channels = float("inf")
    nc = model_dict.get("nc")
    depth = model_dict.get("depth_multiple", 1.0)
    width = model_dict.get("width_multiple", 1.0)
    scales = model_dict.get("scales")
    if scales:
        scale = model_dict.get("scale") or next(iter(scales))
        depth, width, max_channels = scales[scale]

    channels = [ch]
    layers = []
    save = []
    c2 = channels[-1]
    base_modules = {Conv, C2f, HFABlock, BPGSB, MBRConv}
    repeat_modules = {C2f, HFABlock}

    for i, (f, n, module_name, args) in enumerate(model_dict["backbone"] + model_dict["head"]):
        module = _resolve_module(module_name)
        args = [_parse_arg(arg, {"nc": nc}) for arg in args]
        repeats = max(round(n * depth), 1) if n > 1 else n
        original_repeats = repeats

        if module in base_modules:
            c1, c2 = channels[f], args[0]
            if c2 != nc:
                c2 = make_divisible(min(c2, max_channels) * width, 8)
            args = [c1, c2, *args[1:]]
            if module in repeat_modules:
                args.insert(2, repeats)
                repeats = 1
        elif module is AIFI:
            c2 = channels[f]
            args = [channels[f], *args]
        elif module is Concat:
            c2 = sum(channels[x] for x in f)
        elif module is RTDETRDecoder:
            args.insert(1, [channels[x] for x in f])
            c2 = nc
        elif module is nn.Upsample:
            c2 = channels[f]
        else:
            raise ValueError(f"Unsupported module in minimal LFR-DETR parser: {module_name}")

        built = nn.Sequential(*(module(*args) for _ in range(repeats))) if repeats > 1 else module(*args)
        built.np = sum(x.numel() for x in built.parameters())
        built.i, built.f, built.type = i, f, str(module)[8:-2].replace("__main__.", "")
        if verbose:
            print(f"{i:>3}{str(f):>20}{original_repeats:>3}{built.np:10.0f}  {built.type:<45}{str(args):<30}")

        save.extend(x % i for x in ([f] if isinstance(f, int) else f) if x != -1)
        layers.append(built)
        if i == 0:
            channels = []
        channels.append(c2)

    return nn.Sequential(*layers), sorted(save)


def load_yaml(path: Union[str, Path]) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def patch_ultralytics() -> None:
    """Patch Ultralytics so RTDETR/YOLO can instantiate the ported YAML."""
    import ultralytics.nn.tasks as tasks

    tasks.HFABlock = HFABlock
    tasks.BPGSB = BPGSB
    tasks.MBRConv = MBRConv
    tasks.parse_model = parse_lfr_model

    def init_lfr_criterion(self):
        sqal_cfg = self.yaml.get("sqal", {}) if isinstance(getattr(self, "yaml", None), dict) else {}
        nc = getattr(self, "nc", None) or getattr(self.model[-1], "nc", None)
        if sqal_cfg.get("enabled", False):
            return SQALRTDETRDetectionLoss(
                nc=nc,
                use_vfl=True,
                sqal_alpha=float(sqal_cfg.get("alpha", 0.5)),
                sqal_gain=float(sqal_cfg.get("gain", 0.1)),
                sqal_lambda_l1=float(sqal_cfg.get("lambda_l1", 5.0)),
                sqal_lambda_giou=float(sqal_cfg.get("lambda_giou", 2.0)),
                sqal_lambda_cls=float(sqal_cfg.get("lambda_cls", 1.0)),
            )

        from ultralytics.models.utils.loss import RTDETRDetectionLoss

        return RTDETRDetectionLoss(nc=nc, use_vfl=True)

    tasks.RTDETRDetectionModel.init_criterion = init_lfr_criterion


def build_model(cfg: Union[str, Path], ch: int = 3, nc: Optional[int] = None, verbose: bool = True):
    """Build an RTDETRDetectionModel with the runtime patch applied."""
    patch_ultralytics()
    from ultralytics.nn.tasks import RTDETRDetectionModel

    cfg = deepcopy(load_yaml(cfg))
    if nc is not None:
        cfg["nc"] = nc
    return RTDETRDetectionModel(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
