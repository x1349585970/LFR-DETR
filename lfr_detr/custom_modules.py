"""Custom LFR-DETR layers."""

from __future__ import annotations

from typing import List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ultralytics.nn.modules import C2f, Conv


def img2windows(img: Tensor, h_sp: int, w_sp: int) -> Tensor:
    b, c, h, w = img.shape
    img = img.view(b, c, h // h_sp, h_sp, w // w_sp, w_sp)
    return img.permute(0, 2, 4, 3, 5, 1).contiguous().reshape(-1, h_sp * w_sp, c)


def windows2img(img_splits_hw: Tensor, h_sp: int, w_sp: int, h: int, w: int) -> Tensor:
    b = int(img_splits_hw.shape[0] / (h * w / h_sp / w_sp))
    img = img_splits_hw.view(b, h // h_sp, w // w_sp, h_sp, w_sp, -1)
    return img.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, h, w, -1)


def meshgrid_ij(*tensors: Tensor) -> Tuple[Tensor, ...]:
    try:
        return torch.meshgrid(*tensors, indexing="ij")
    except TypeError:
        return torch.meshgrid(*tensors)


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: Tensor) -> Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        return x.div(keep_prob) * random_tensor.floor()


class FrequencyProjection(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.conv_1 = nn.Conv2d(dim, dim // 2, 1, 1, 0)
        self.act = nn.GELU()
        self.res_2 = nn.Sequential(
            nn.MaxPool2d(3, 1, 1),
            nn.Conv2d(dim // 4, dim // 4, 1, 1, 0),
            nn.GELU(),
        )
        self.conv_out = nn.Conv2d(dim // 2, dim, 1, 1, 0)

    def forward(self, x: Tensor) -> Tensor:
        res = x
        x1, x2 = self.conv_1(x).chunk(2, dim=1)
        return self.conv_out(torch.cat((self.act(x1), self.res_2(x2)), dim=1)) + res


class ChannelProjection(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        inner = dim // 6
        self.pro_in = nn.Conv2d(dim, inner, 1, 1, 0)
        self.ci1 = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(inner, inner, kernel_size=1))
        self.ci2 = nn.Sequential(
            nn.Conv2d(inner, inner, kernel_size=3, stride=1, padding=1, groups=inner),
            nn.Conv2d(inner, inner, 7, stride=1, padding=9, groups=inner, dilation=3),
            nn.Conv2d(inner, inner, kernel_size=1),
        )
        self.pro_out = nn.Conv2d(inner, dim, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        x = self.pro_in(x)
        return self.pro_out(x * self.ci1(x) * self.ci2(x))


class SpatialProjection(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        inner = dim // 6
        self.pro_in = nn.Conv2d(dim, inner, 1, 1, 0)
        self.dwconv = nn.Conv2d(inner, inner, kernel_size=3, stride=1, padding=1, groups=inner)
        self.pro_out = nn.Conv2d(dim // 12, dim, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        x1, x2 = self.dwconv(self.pro_in(x)).chunk(2, dim=1)
        return self.pro_out(F.gelu(x1) * x2)


class DynamicPosBias(nn.Module):
    def __init__(self, dim: int, num_heads: int, residual: bool):
        super().__init__()
        self.residual = residual
        self.num_heads = num_heads
        self.pos_dim = dim // 4
        self.pos_proj = nn.Linear(2, self.pos_dim)
        self.pos1 = nn.Sequential(nn.LayerNorm(self.pos_dim), nn.ReLU(inplace=True), nn.Linear(self.pos_dim, self.pos_dim))
        self.pos2 = nn.Sequential(nn.LayerNorm(self.pos_dim), nn.ReLU(inplace=True), nn.Linear(self.pos_dim, self.pos_dim))
        self.pos3 = nn.Sequential(nn.LayerNorm(self.pos_dim), nn.ReLU(inplace=True), nn.Linear(self.pos_dim, self.num_heads))

    def forward(self, biases: Tensor) -> Tensor:
        pos = self.pos_proj(biases)
        if self.residual:
            pos = pos + self.pos1(pos)
            pos = pos + self.pos2(pos)
            return self.pos3(pos)
        return self.pos3(self.pos2(self.pos1(pos)))


class SpatialAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        idx: int,
        split_size: List[int],
        dim_out: Optional[int] = None,
        num_heads: int = 6,
        attn_drop: float = 0.0,
        qk_scale: Optional[float] = None,
        position_bias: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.dim_out = dim_out or dim
        self.split_size = split_size
        self.num_heads = num_heads
        self.idx = idx
        self.position_bias = position_bias
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim**-0.5
        self.h_sp, self.w_sp = (split_size[0], split_size[1]) if idx == 0 else (split_size[1], split_size[0])

        if self.position_bias:
            self.pos = DynamicPosBias(self.dim // 4, self.num_heads, residual=False)
            bias_h = torch.arange(1 - self.h_sp, self.h_sp)
            bias_w = torch.arange(1 - self.w_sp, self.w_sp)
            biases = torch.stack(meshgrid_ij(bias_h, bias_w)).flatten(1).transpose(0, 1).contiguous().float()
            self.register_buffer("rpe_biases", biases)

            coords_h = torch.arange(self.h_sp)
            coords_w = torch.arange(self.w_sp)
            coords = torch.stack(meshgrid_ij(coords_h, coords_w))
            coords_flatten = torch.flatten(coords, 1)
            relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
            relative_coords = relative_coords.permute(1, 2, 0).contiguous()
            relative_coords[:, :, 0] += self.h_sp - 1
            relative_coords[:, :, 1] += self.w_sp - 1
            relative_coords[:, :, 0] *= 2 * self.w_sp - 1
            self.register_buffer("relative_position_index", relative_coords.sum(-1))

        self.attn_drop = nn.Dropout(attn_drop)

    def im2win(self, x: Tensor, h: int, w: int) -> Tensor:
        b, _, c = x.shape
        x = x.transpose(-2, -1).contiguous().view(b, c, h, w)
        x = img2windows(x, self.h_sp, self.w_sp)
        return x.reshape(-1, self.h_sp * self.w_sp, self.num_heads, c // self.num_heads).permute(0, 2, 1, 3).contiguous()

    def forward(self, qkv: Tensor, h: int, w: int, mask: Optional[Tensor] = None) -> Tensor:
        q, k, v = qkv[0], qkv[1], qkv[2]
        b, length, c = q.shape
        assert length == h * w, "flatten img_tokens has wrong size"

        q = self.im2win(q, h, w) * self.scale
        k = self.im2win(k, h, w)
        v = self.im2win(v, h, w)
        attn = q @ k.transpose(-2, -1)

        if self.position_bias:
            pos = self.pos(self.rpe_biases)
            relative_position_bias = pos[self.relative_position_index.view(-1)].view(self.h_sp * self.w_sp, self.h_sp * self.w_sp, -1)
            attn = attn + relative_position_bias.permute(2, 0, 1).contiguous().unsqueeze(0)

        if mask is not None:
            nw = mask.shape[0]
            attn = (attn.view(b, nw, self.num_heads, attn.shape[3], attn.shape[3]) + mask.unsqueeze(1).unsqueeze(0)).view(
                -1, self.num_heads, attn.shape[3], attn.shape[3]
            )

        attn = F.softmax(attn, dim=-1, dtype=attn.dtype)
        x = (self.attn_drop(attn) @ v).transpose(1, 2).reshape(-1, self.h_sp * self.w_sp, c)
        return windows2img(x, self.h_sp, self.w_sp, h, w)


class SpatialFrequencyAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        reso: int = 64,
        split_size: Optional[List[int]] = None,
        shift_size: Optional[List[int]] = None,
        qkv_bias: bool = False,
        qk_scale: Optional[float] = None,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        b_idx: int = 0,
    ):
        super().__init__()
        split_size = split_size or [2, 4]
        shift_size = shift_size or [1, 2]
        self.dim = dim
        self.num_heads = num_heads
        self.split_size = split_size
        self.shift_size = shift_size
        self.b_idx = b_idx
        self.patches_resolution = reso
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.hf = nn.Linear(dim, dim, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(drop)
        self.dw_block = nn.Sequential(nn.Conv2d(dim, dim, 1, 1, 0), nn.Conv2d(dim, dim, 3, 1, 1, groups=dim))
        self.attns = nn.ModuleList(
            [
                SpatialAttention(dim // 2, idx=i, split_size=split_size, num_heads=num_heads // 2, dim_out=dim // 2, qk_scale=qk_scale, attn_drop=attn_drop)
                for i in range(2)
            ]
        )
        self.register_buffer("attn_mask_0", None)
        self.register_buffer("attn_mask_1", None)
        self.channel_projection = ChannelProjection(dim)
        self.spatial_projection = SpatialProjection(dim)
        self.frequency_projection = FrequencyProjection(dim)

    def calculate_mask(self, h: int, w: int) -> Tuple[Tensor, Tensor]:
        img_mask_0 = torch.zeros((1, h, w, 1))
        img_mask_1 = torch.zeros((1, h, w, 1))
        h_slices_0 = (slice(0, -self.split_size[0]), slice(-self.split_size[0], -self.shift_size[0]), slice(-self.shift_size[0], None))
        w_slices_0 = (slice(0, -self.split_size[1]), slice(-self.split_size[1], -self.shift_size[1]), slice(-self.shift_size[1], None))
        h_slices_1 = (slice(0, -self.split_size[1]), slice(-self.split_size[1], -self.shift_size[1]), slice(-self.shift_size[1], None))
        w_slices_1 = (slice(0, -self.split_size[0]), slice(-self.split_size[0], -self.shift_size[0]), slice(-self.shift_size[0], None))

        cnt = 0
        for hs in h_slices_0:
            for ws in w_slices_0:
                img_mask_0[:, hs, ws, :] = cnt
                cnt += 1
        cnt = 0
        for hs in h_slices_1:
            for ws in w_slices_1:
                img_mask_1[:, hs, ws, :] = cnt
                cnt += 1

        img_mask_0 = img_mask_0.view(1, h // self.split_size[0], self.split_size[0], w // self.split_size[1], self.split_size[1], 1)
        mask_windows_0 = img_mask_0.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, self.split_size[0] * self.split_size[1])
        attn_mask_0 = mask_windows_0.unsqueeze(1) - mask_windows_0.unsqueeze(2)

        img_mask_1 = img_mask_1.view(1, h // self.split_size[1], self.split_size[1], w // self.split_size[0], self.split_size[0], 1)
        mask_windows_1 = img_mask_1.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, self.split_size[1] * self.split_size[0])
        attn_mask_1 = mask_windows_1.unsqueeze(1) - mask_windows_1.unsqueeze(2)
        return (
            attn_mask_0.masked_fill(attn_mask_0 != 0, float(-100.0)).masked_fill(attn_mask_0 == 0, float(0.0)),
            attn_mask_1.masked_fill(attn_mask_1 != 0, float(-100.0)).masked_fill(attn_mask_1 == 0, float(0.0)),
        )

    def forward(self, x: Tensor, h: int, w: int) -> Tensor:
        b, length, c = x.shape
        assert length == h * w, "flatten img_tokens has wrong size"

        hf = self.frequency_projection(self.hf(x).transpose(-2, -1).contiguous().view(b, c, h, w))
        qkv = self.qkv(x).reshape(b, -1, 3, c).permute(2, 0, 1, 3)
        v = qkv[2].transpose(-2, -1).contiguous().view(b, c, h, w)

        max_split_size = max(self.split_size)
        pad_r = (max_split_size - w % max_split_size) % max_split_size
        pad_b = (max_split_size - h % max_split_size) % max_split_size
        qkv = F.pad(qkv.reshape(3 * b, h, w, c).permute(0, 3, 1, 2), (0, pad_r, 0, pad_b)).reshape(3, b, c, -1).transpose(-2, -1)
        hh, ww = h + pad_b, w + pad_r

        x1 = self.attns[0](qkv[:, :, :, : c // 2], hh, ww)[:, :h, :w, :].reshape(b, length, c // 2)
        x2 = self.attns[1](qkv[:, :, :, c // 2 :], hh, ww)[:, :h, :w, :].reshape(b, length, c // 2)
        attended_x = torch.cat([x1, x2], dim=2)

        conv_x = self.dw_block(v)
        channel_map = self.channel_projection(conv_x)
        conv_x = conv_x + channel_map
        hf = hf + channel_map
        channel_map = channel_map.mean(dim=(2, 3), keepdim=True).permute(0, 2, 3, 1).contiguous().view(b, 1, c)

        attention_reshape = attended_x.transpose(-2, -1).contiguous().view(b, c, h, w)
        spatial_map = self.spatial_projection(attention_reshape)
        hf = hf + attention_reshape

        hf_channel = hf.mean(dim=(2, 3), keepdim=True).permute(0, 2, 3, 1).contiguous().view(b, 1, c)
        attended_x = attended_x * torch.sigmoid(channel_map) * torch.sigmoid(hf_channel)
        conv_x = torch.sigmoid(spatial_map) * conv_x * torch.sigmoid(hf)
        x = attended_x + conv_x.permute(0, 2, 3, 1).contiguous().view(b, length, c) + hf.permute(0, 2, 3, 1).contiguous().view(b, length, c)
        return self.proj_drop(self.proj(x))


class ChannelTransposedAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8, qkv_bias: bool = False, attn_drop: float = 0.0, proj_drop: float = 0.0, **_: object):
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.channel_projection = ChannelProjection(dim)
        self.spatial_projection = SpatialProjection(dim)
        self.dwconv = nn.Sequential(nn.Conv2d(dim, dim, 1), nn.Conv2d(dim, dim, 3, 1, 1, groups=dim))

    def forward(self, x: Tensor, h: int, w: int) -> Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0].transpose(-2, -1), qkv[1].transpose(-2, -1), qkv[2].transpose(-2, -1)
        v_img = v.reshape(b, c, n).contiguous().view(b, c, h, w)
        attn = (F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).transpose(-2, -1)) * self.temperature
        attended_x = (self.attn_drop(attn.softmax(dim=-1)) @ v).permute(0, 3, 1, 2).reshape(b, n, c)

        attention_reshape = attended_x.transpose(-2, -1).contiguous().view(b, c, h, w)
        channel_map = self.channel_projection(attention_reshape)
        attended_x = attended_x + channel_map.permute(0, 2, 3, 1).contiguous().view(b, n, c)
        channel_map = channel_map.mean(dim=(2, 3), keepdim=True)

        conv_x = self.dwconv(v_img)
        spatial_map = self.spatial_projection(conv_x).permute(0, 2, 3, 1).contiguous().view(b, n, c)
        attended_x = attended_x * torch.sigmoid(spatial_map)
        conv_x = (conv_x * torch.sigmoid(channel_map)).permute(0, 2, 3, 1).contiguous().view(b, n, c)
        return self.proj_drop(self.proj(attended_x + conv_x))


class FrequencyGate(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.conv = nn.Sequential(nn.Conv2d(dim, dim, 1, 1, 0), nn.Conv2d(dim, dim, 3, 1, 1, groups=dim))

    def forward(self, x: Tensor, h: int, w: int) -> Tensor:
        b, _, c = x.shape
        x1, x2 = x.chunk(2, dim=-1)
        x2 = self.conv(self.norm(x2).transpose(1, 2).contiguous().view(b, c // 2, h, w)).flatten(2).transpose(-1, -2).contiguous()
        return x1 * x2


class DFFN(nn.Module):
    def __init__(self, in_features: int, hidden_features: Optional[int] = None, out_features: Optional[int] = None, act_layer: type[nn.Module] = nn.GELU, drop: float = 0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fg = FrequencyGate(hidden_features // 2)
        self.fc2 = nn.Linear(hidden_features // 2, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: Tensor, h: int, w: int) -> Tensor:
        x = self.drop(self.act(self.fc1(x)))
        x = self.drop(self.fg(x, h, w))
        return self.drop(self.fc2(x))


class _HFABlockUnit(nn.Module):
    """Single Hybrid Frequency Attention unit used inside HFABlock."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        reso: int = 64,
        split_size: Optional[List[int]] = None,
        shift_size: Optional[List[int]] = None,
        expansion_factor: float = 4.0,
        qkv_bias: bool = False,
        qk_scale: Optional[float] = None,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        act_layer: type[nn.Module] = nn.GELU,
        norm_layer: type[nn.Module] = nn.LayerNorm,
        b_idx: int = 0,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.norm2 = norm_layer(dim)
        if b_idx % 2 == 0:
            self.attn = SpatialFrequencyAttention(dim, num_heads=num_heads, reso=reso, split_size=split_size, shift_size=shift_size, qkv_bias=qkv_bias, qk_scale=qk_scale, drop=drop, attn_drop=attn_drop, b_idx=b_idx)
        else:
            self.attn = ChannelTransposedAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.ffn = DFFN(in_features=dim, hidden_features=int(dim * expansion_factor), out_features=dim, act_layer=act_layer)

    def forward(self, x: Tensor) -> Tensor:
        b, c, h, w = x.size()
        x = x.flatten(2).transpose(1, 2)
        x = x + self.drop_path(self.attn(self.norm1(x), h, w))
        x = x + self.drop_path(self.ffn(self.norm2(x), h, w))
        return x.transpose(1, 2).reshape((b, c, h, w))


class HFABlock(C2f):
    """Hybrid Frequency Attention Block."""

    def __init__(self, c1: int, c2: int, n: int = 1, reso: Optional[int] = None, shortcut: bool = False, g: int = 1, e: float = 0.5):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(_HFABlockUnit(self.c, reso=reso) for _ in range(n))


class BPGSB(nn.Module):
    """Bi-Path Group Shuffle Block."""

    def __init__(self, c1: int, c2: int):
        super().__init__()
        self.c = c2 // 4
        self.gconv = Conv(self.c, self.c, g=self.c)
        self.conv1 = Conv(c1, c2, 1)
        self.conv2 = nn.Sequential(Conv(c2, c2, 1), Conv(c2, c2, 1))

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv1(x)
        x1, x2 = torch.split(x, [self.c, x.size(1) - self.c], 1)
        x1 = self.gconv(x1)
        b, n, h, w = x1.size()
        y = x1.reshape(b * n // 2, 2, h * w).permute(1, 0, 2).reshape(2, -1, n // 2, h, w)
        x = torch.cat([torch.cat((y[0], y[1]), 1), x2], 1)
        return x + self.conv2(x)


class Block1x1(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: Union[int, Tuple[int]] = 1, padding: Union[int, Tuple[int]] = 0, deploy: bool = False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.padding = padding
        self.bias = False
        self.deploy = deploy
        if deploy:
            self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, padding=padding, bias=True)
        else:
            self.conv1 = Conv(in_channels, out_channels, k=1, s=stride, p=padding, act=False)
            self.conv2 = Conv(out_channels, out_channels, k=1, s=1, p=padding, act=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(x) if self.deploy else self.conv2(self.conv1(x))

    def _fuse_bn_tensor(self, conv: Conv) -> Tuple[Tensor, Tensor]:
        kernel = conv.conv.weight
        running_mean = conv.bn.running_mean
        running_var = conv.bn.running_var
        gamma = conv.bn.weight
        beta = conv.bn.bias
        std = (running_var + conv.bn.eps).sqrt()
        return kernel * (gamma / std).reshape(-1, 1, 1, 1), beta - running_mean * gamma / std

    def switch_to_deploy(self) -> None:
        kernel1, bias1 = self._fuse_bn_tensor(self.conv1)
        kernel2, bias2 = self._fuse_bn_tensor(self.conv2)
        self.conv = nn.Conv2d(self.in_channels, self.out_channels, kernel_size=1, stride=self.stride, padding=self.padding, bias=True)
        self.conv.weight.data = torch.einsum("oi,icjk->ocjk", kernel2.squeeze(3).squeeze(2), kernel1)
        self.conv.bias.data = bias2 + (bias1.view(1, -1, 1, 1) * kernel2).sum(3).sum(2).sum(1)
        del self.conv1, self.conv2
        self.deploy = True


class Block3x3(Block1x1):
    def __init__(self, in_channels: int, out_channels: int, stride: Union[int, Tuple[int]] = 1, padding: Union[int, Tuple[int]] = 0, deploy: bool = False):
        nn.Module.__init__(self)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.padding = padding
        self.bias = False
        self.deploy = deploy
        if deploy:
            self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=padding, bias=True)
        else:
            self.conv1 = Conv(in_channels, out_channels, k=3, s=stride, p=padding, act=False)
            self.conv2 = Conv(out_channels, out_channels, k=1, s=1, p=0, act=False)

    def switch_to_deploy(self) -> None:
        kernel1, bias1 = self._fuse_bn_tensor(self.conv1)
        kernel2, bias2 = self._fuse_bn_tensor(self.conv2)
        self.conv = nn.Conv2d(self.in_channels, self.out_channels, kernel_size=3, stride=self.stride, padding=self.padding, bias=True)
        self.conv.weight.data = torch.einsum("oi,icjk->ocjk", kernel2.squeeze(3).squeeze(2), kernel1)
        self.conv.bias.data = bias2 + (bias1.view(1, -1, 1, 1) * kernel2).sum(3).sum(2).sum(1)
        del self.conv1, self.conv2
        self.deploy = True


class MBRConv(nn.Module):
    """Multi-Branch Re-parameterizable Convolution."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Tuple[int]] = 3,
        stride: Union[int, Tuple[int]] = 1,
        padding: Union[int, Tuple[int]] = 1,
        padding_mode: Optional[str] = "zeros",
        deploy: bool = False,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.deploy = deploy
        assert kernel_size == 3
        assert padding == 1
        self.act = nn.SiLU()
        if deploy:
            self.reparam_3x3 = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=True, padding_mode=padding_mode)
        else:
            self.path_residual = nn.BatchNorm2d(in_channels) if out_channels == in_channels and stride == 1 else None
            self.path_3x3_1 = Block3x3(in_channels, out_channels, stride=stride, padding=padding)
            self.path_3x3_2 = Block3x3(in_channels, out_channels, stride=stride, padding=padding)
            self.path_1x1 = Block1x1(in_channels, out_channels, stride=stride, padding=padding - kernel_size // 2)

    def forward(self, inputs: Tensor) -> Tensor:
        if hasattr(self, "reparam_3x3"):
            return self.act(self.reparam_3x3(inputs))
        id_out = 0 if self.path_residual is None else self.path_residual(inputs)
        return self.act(self.path_3x3_1(inputs) + self.path_3x3_2(inputs) + self.path_1x1(inputs) + id_out)

    def _pad_1x1_to_3x3_tensor(self, kernel1x1: Optional[Tensor]) -> Union[Tensor, int]:
        return 0 if kernel1x1 is None else F.pad(kernel1x1, [1, 1, 1, 1])

    def _fuse_bn_tensor(self, conv: Optional[nn.Module]) -> Tuple[Union[Tensor, int], Union[Tensor, int]]:
        if conv is None:
            return 0, 0
        if isinstance(conv, Conv):
            kernel = conv.conv.weight
            running_mean = conv.bn.running_mean
            running_var = conv.bn.running_var
            gamma = conv.bn.weight
            beta = conv.bn.bias
            eps = conv.bn.eps
        else:
            assert isinstance(conv, (nn.SyncBatchNorm, nn.BatchNorm2d))
            if not hasattr(self, "id_tensor"):
                kernel_value = np.zeros((self.in_channels, self.in_channels, 3, 3), dtype=np.float32)
                for i in range(self.in_channels):
                    kernel_value[i, i, 1, 1] = 1
                self.id_tensor = torch.from_numpy(kernel_value).to(conv.weight.device)
            kernel = self.id_tensor
            running_mean = conv.running_mean
            running_var = conv.running_var
            gamma = conv.weight
            beta = conv.bias
            eps = conv.eps
        std = (running_var + eps).sqrt()
        return kernel * (gamma / std).reshape(-1, 1, 1, 1), beta - running_mean * gamma / std

    def get_equivalent_kernel_bias(self) -> Tuple[Tensor, Tensor]:
        self.path_3x3_1.switch_to_deploy()
        kernel3x3_1, bias3x3_1 = self.path_3x3_1.conv.weight.data, self.path_3x3_1.conv.bias.data
        self.path_3x3_2.switch_to_deploy()
        kernel3x3_2, bias3x3_2 = self.path_3x3_2.conv.weight.data, self.path_3x3_2.conv.bias.data
        self.path_1x1.switch_to_deploy()
        kernel1x1, bias1x1 = self.path_1x1.conv.weight.data, self.path_1x1.conv.bias.data
        kernelid, biasid = self._fuse_bn_tensor(self.path_residual)
        return kernel3x3_1 + kernel3x3_2 + self._pad_1x1_to_3x3_tensor(kernel1x1) + kernelid, bias3x3_1 + bias3x3_2 + bias1x1 + biasid

    def switch_to_deploy(self) -> None:
        if hasattr(self, "reparam_3x3"):
            return
        kernel, bias = self.get_equivalent_kernel_bias()
        self.reparam_3x3 = nn.Conv2d(self.in_channels, self.out_channels, self.kernel_size, self.stride, self.padding, bias=True)
        self.reparam_3x3.weight.data = kernel
        self.reparam_3x3.bias.data = bias
        del self.path_3x3_1, self.path_3x3_2, self.path_1x1
        if hasattr(self, "path_residual"):
            del self.path_residual
        if hasattr(self, "id_tensor"):
            del self.id_tensor
        self.deploy = True

