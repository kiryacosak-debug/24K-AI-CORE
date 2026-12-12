"""Native-from-scratch visual perception backbone for 24K-AI-CORE.

The encoder learns patch-level and global image representations. It is not
pretrained and does not claim semantic competence until trained on suitable data.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass(frozen=True)
class VisionEncoderOutput:
    tokens: Tensor
    pooled: Tensor
    feature_pyramid: tuple[Tensor, ...]
    patch_grid: tuple[int, int]


def _position_embedding(height: int, width: int, dimension: int, device: torch.device) -> Tensor:
    quarter = max(1, dimension // 4)
    frequencies = 1.0 / (10_000 ** (
        torch.arange(quarter, device=device, dtype=torch.float32) / quarter
    ))
    y = torch.arange(height, device=device, dtype=torch.float32)[:, None] * frequencies[None]
    x = torch.arange(width, device=device, dtype=torch.float32)[:, None] * frequencies[None]
    y = torch.cat((y.sin(), y.cos()), dim=-1)
    x = torch.cat((x.sin(), x.cos()), dim=-1)
    grid = torch.cat((
        y[:, None, :].expand(height, width, -1),
        x[None, :, :].expand(height, width, -1),
    ), dim=-1).reshape(1, height * width, -1)
    return F.pad(grid, (0, max(0, dimension - grid.shape[-1])))[..., :dimension]


class NativeVisionEncoder(nn.Module):
    """Trainable RGB patch transformer with multi-scale convolutional features."""

    architecture_id = "24k-native-vision-encoder"
    architecture_revision = "1"

    def __init__(
        self, *, width: int = 384, depth: int = 8, heads: int = 6,
        patch_size: int = 16, max_patches: int = 4096,
        projection_dim: int = 512, dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if min(width, depth, heads, patch_size, max_patches, projection_dim) <= 0:
            raise ValueError("vision encoder dimensions must be positive")
        if width % heads:
            raise ValueError("width must be divisible by heads")
        if patch_size < 4 or patch_size % 4:
            raise ValueError("patch_size must be a positive multiple of four")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0,1)")
        self.width = width
        self.patch_size = patch_size
        self.max_patches = max_patches
        self.stem = nn.Sequential(
            nn.Conv2d(3, width // 4, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(1, width // 4), nn.GELU(),
            nn.Conv2d(width // 4, width // 2, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(1, width // 2), nn.GELU(),
        )
        self.patch_projection = nn.Conv2d(
            width // 2, width, kernel_size=patch_size // 4, stride=patch_size // 4,
        )
        self.mask_token = nn.Parameter(torch.zeros(1, 1, width))
        nn.init.normal_(self.mask_token, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=width, nhead=heads, dim_feedforward=width * 4,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=depth, enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(width)
        self.global_projection = nn.Sequential(
            nn.Linear(width, width), nn.GELU(), nn.Linear(width, projection_dim),
        )
        self.patch_decoder = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width * 2), nn.GELU(),
            nn.Linear(width * 2, patch_size * patch_size * 3),
        )

    def patchify(self, images: Tensor) -> Tensor:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("images must have shape [batch,3,height,width]")
        batch, _, height, width = images.shape
        if height % self.patch_size or width % self.patch_size:
            raise ValueError("image height and width must be divisible by patch_size")
        patches = images.reshape(
            batch, 3, height // self.patch_size, self.patch_size,
            width // self.patch_size, self.patch_size,
        )
        return patches.permute(0, 2, 4, 3, 5, 1).reshape(
            batch, (height // self.patch_size) * (width // self.patch_size),
            self.patch_size * self.patch_size * 3,
        )

    def forward(self, images: Tensor, *, patch_mask: Tensor | None = None) -> VisionEncoderOutput:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("images must have shape [batch,3,height,width]")
        if not torch.is_floating_point(images) or not bool(torch.isfinite(images).all()):
            raise ValueError("images must be finite floating point tensors")
        if bool(torch.any((images < 0) | (images > 1))):
            raise ValueError("RGB images must be normalized to [0,1]")
        batch, _, height, width = images.shape
        if height % self.patch_size or width % self.patch_size:
            raise ValueError("image dimensions must be divisible by patch_size")
        stem = self.stem(images)
        grid = self.patch_projection(stem)
        grid_h, grid_w = grid.shape[-2:]
        count = grid_h * grid_w
        if count > self.max_patches:
            raise ValueError("image exceeds configured max_patches")
        tokens = grid.flatten(2).transpose(1, 2)
        tokens = tokens + _position_embedding(grid_h, grid_w, self.width, tokens.device)
        if patch_mask is not None:
            if patch_mask.shape != (batch, count):
                raise ValueError("patch_mask must have shape [batch, number_of_patches]")
            patch_mask = patch_mask.to(device=tokens.device, dtype=torch.bool)
            tokens = torch.where(patch_mask.unsqueeze(-1), self.mask_token.to(tokens.dtype), tokens)
        encoded = self.norm(self.transformer(tokens))
        pooled = self.global_projection(encoded.mean(dim=1))
        # Spatial summaries at progressively coarser scales retain layout cues.
        feature_map = encoded.transpose(1, 2).reshape(batch, self.width, grid_h, grid_w)
        pyramid = tuple(
            F.adaptive_avg_pool2d(feature_map, (max(1, grid_h // scale), max(1, grid_w // scale)))
            for scale in (1, 2, 4)
        )
        return VisionEncoderOutput(encoded, pooled, pyramid, (grid_h, grid_w))

    def reconstruct_patches(self, output: VisionEncoderOutput) -> Tensor:
        """Decode each encoded patch into its RGB pixel block for self-supervision."""
        return self.patch_decoder(output.tokens)
