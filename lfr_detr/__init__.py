"""LFR-DETR with HFABlock, BPGSB, MBRConv, and SQAL."""

from .ultralytics_patch import patch_ultralytics

__all__ = ["patch_ultralytics"]
