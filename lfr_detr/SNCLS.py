import torch
import torch.nn as nn


class NumericalAlignment(nn.Module):
    """
    Numerical Alignment (NA):
    Project pruned multi-scale features to a unified dimension.
    """

    def __init__(self, in_channels_list, c_fp=256):
        super().__init__()
        assert c_fp % 8 == 0 or c_fp % 16 == 0

        self.proj = nn.ModuleList([
            nn.Conv2d(c, c_fp, kernel_size=1, bias=False)
            for c in in_channels_list
        ])

        self.alpha = nn.Parameter(torch.ones(len(in_channels_list)))

    def forward(self, features):
        aligned = []
        for i, x in enumerate(features):
            x = self.proj[i](x)
            x = self.alpha[i] * x
            aligned.append(x)
        return aligned


class SNCLS:
    """
    Structure-Numerical Collaborative Lightweighting Strategy.
    """

    def __init__(
        self,
        model,
        shallow_keywords=None,
        residual_groups=None,
        shallow_prune_rate=0.2,
        deep_prune_rate=0.4,
    ):
        self.model = model
        self.shallow_keywords = shallow_keywords or ["P3", "stage1", "stage2"]
        self.residual_groups = residual_groups or []
        self.shallow_prune_rate = shallow_prune_rate
        self.deep_prune_rate = deep_prune_rate

    def compute_bn_importance(self):
        importance = {}

        for name, module in self.model.named_modules():
            if isinstance(module, nn.BatchNorm2d):
                importance[name] = module.weight.data.abs().clone()

        return importance

    def generate_pruning_masks(self, importance):
        masks = {}

        for name, scores in importance.items():
            prune_rate = self._get_prune_rate(name)
            num_channels = scores.numel()
            keep_num = max(1, int(num_channels * (1 - prune_rate)))

            _, keep_idx = torch.topk(scores, keep_num)
            mask = torch.zeros_like(scores, dtype=torch.bool)
            mask[keep_idx] = True

            masks[name] = mask

        return masks

    def apply_structural_constraints(self, masks):
        """
        Enforce the same retained channels for residual-connected branches.
        """

        for group in self.residual_groups:
            valid_masks = [masks[name] for name in group if name in masks]

            if len(valid_masks) <= 1:
                continue

            shared_mask = valid_masks[0].clone()
            for m in valid_masks[1:]:
                shared_mask = shared_mask & m

            if shared_mask.sum() == 0:
                shared_mask[valid_masks[0].nonzero()[0]] = True

            for name in group:
                if name in masks:
                    masks[name] = shared_mask.clone()

        return masks

    def apply_channel_masks(self, masks):
        """
        Soft pruning:
        Zero out unimportant BN channels.
        This keeps the graph runnable and prepares for later structural pruning.
        """

        for name, module in self.model.named_modules():
            if isinstance(module, nn.BatchNorm2d) and name in masks:
                mask = masks[name].to(module.weight.device)

                module.weight.data *= mask.float()
                module.bias.data *= mask.float()
                module.running_mean.data *= mask.float()
                module.running_var.data *= mask.float()

        return self.model

    def run(self):
        importance = self.compute_bn_importance()
        masks = self.generate_pruning_masks(importance)
        masks = self.apply_structural_constraints(masks)
        pruned_model = self.apply_channel_masks(masks)

        return pruned_model, masks

    def _get_prune_rate(self, name):
        for key in self.shallow_keywords:
            if key in name:
                return self.shallow_prune_rate
        return self.deep_prune_rate