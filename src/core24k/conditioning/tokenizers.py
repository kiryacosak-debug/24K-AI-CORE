"""Trainable modality tokenizers for visual conditioning.

These modules consume raw RGB images or already-extracted identity features,
pose keypoints, depth maps and edit maps. They do not detect faces or estimate
pose/depth from images.
"""
from __future__ import annotations

from typing import Mapping
import torch
from torch import Tensor, nn


class IdentityFeatureTokenizer(nn.Module):
    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        if min(input_dim, output_dim) <= 0:
            raise ValueError("identity tokenizer dimensions must be positive")
        self.input_dim = input_dim
        self.network = nn.Sequential(
            nn.LayerNorm(input_dim), nn.Linear(input_dim, output_dim * 2),
            nn.GELU(), nn.Linear(output_dim * 2, output_dim),
        )

    def forward(self, features: Tensor) -> Tensor:
        if features.ndim == 2:
            features = features.unsqueeze(1)
        if features.ndim != 3 or features.shape[-1] != self.input_dim:
            raise ValueError("identity features must have shape [B,D] or [B,N,D]")
        if not torch.isfinite(features).all():
            raise ValueError("identity features must be finite")
        return self.network(features)


class RGBImageTokenizer(nn.Module):
    """Learned patch embedding for normalized RGB pixels; no pretrained encoder."""

    def __init__(self, output_dim: int, *, patch_size: int = 16,
                 max_patches: int = 1024) -> None:
        super().__init__()
        if min(output_dim, patch_size, max_patches) <= 0:
            raise ValueError("RGB image tokenizer dimensions must be positive")
        self.patch_size = patch_size
        self.max_patches = max_patches
        self.projection = nn.Conv2d(3, output_dim, kernel_size=patch_size, stride=patch_size)
        self.position = nn.Embedding(max_patches, output_dim)
        self.norm = nn.LayerNorm(output_dim)

    def forward(self, image: Tensor) -> Tensor:
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError("RGB image must have shape [B,3,H,W]")
        if not torch.isfinite(image).all():
            raise ValueError("RGB image pixels must be finite")
        if torch.any((image < 0) | (image > 1)):
            raise ValueError("RGB image pixels must be normalized to [0,1]")
        height, width = image.shape[-2:]
        if height < self.patch_size or width < self.patch_size:
            raise ValueError("RGB image dimensions must be at least one patch")
        if height % self.patch_size or width % self.patch_size:
            raise ValueError("RGB image height and width must be divisible by patch_size")
        count = (height // self.patch_size) * (width // self.patch_size)
        if count > self.max_patches:
            raise ValueError("RGB image exceeds configured max_patches")
        tokens = self.projection(image).flatten(2).transpose(1, 2)
        positions = torch.arange(count, device=image.device)
        return self.norm(tokens + self.position(positions)[None, :, :])


class PoseKeypointTokenizer(nn.Module):
    def __init__(self, output_dim: int, max_keypoints: int = 256,
                 confidence_threshold: float = 0.05) -> None:
        super().__init__()
        if output_dim <= 0 or max_keypoints <= 0:
            raise ValueError("pose tokenizer dimensions must be positive")
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be in [0,1]")
        self.max_keypoints = max_keypoints
        self.confidence_threshold = confidence_threshold
        self.projection = nn.Sequential(
            nn.Linear(3, output_dim), nn.GELU(), nn.Linear(output_dim, output_dim),
        )
        self.position = nn.Embedding(max_keypoints, output_dim)

    def forward(self, keypoints: Tensor) -> tuple[Tensor, Tensor]:
        if keypoints.ndim != 3 or keypoints.shape[-1] != 3:
            raise ValueError("pose keypoints must have shape [B,K,3] (x,y,confidence)")
        batch, count, _ = keypoints.shape
        if count == 0 or count > self.max_keypoints:
            raise ValueError("pose keypoint count is outside configured bounds")
        if not torch.isfinite(keypoints).all():
            raise ValueError("pose keypoints must be finite")
        if torch.any((keypoints[..., :2] < 0) | (keypoints[..., :2] > 1)):
            raise ValueError("pose x/y coordinates must be normalized to [0,1]")
        if torch.any((keypoints[..., 2] < 0) | (keypoints[..., 2] > 1)):
            raise ValueError("pose confidence must be in [0,1]")
        indices = torch.arange(count, device=keypoints.device)
        tokens = self.projection(keypoints) + self.position(indices)[None, :, :]
        mask = keypoints[..., 2] >= self.confidence_threshold
        if not torch.all(mask.any(dim=1)):
            raise ValueError("each pose must contain at least one confident keypoint")
        return tokens, mask


class SpatialMapTokenizer(nn.Module):
    def __init__(self, input_channels: int, output_dim: int, patch_size: int = 8) -> None:
        super().__init__()
        if min(input_channels, output_dim, patch_size) <= 0:
            raise ValueError("spatial tokenizer dimensions must be positive")
        self.input_channels = input_channels
        self.patch_size = patch_size
        self.projection = nn.Conv2d(
            input_channels, output_dim, kernel_size=patch_size, stride=patch_size
        )
        self.norm = nn.LayerNorm(output_dim)

    def forward(self, spatial_map: Tensor) -> Tensor:
        if spatial_map.ndim != 4 or spatial_map.shape[1] != self.input_channels:
            raise ValueError("spatial map must have shape [B,C,H,W] with configured channels")
        height, width = spatial_map.shape[-2:]
        if height % self.patch_size or width % self.patch_size:
            raise ValueError("spatial map height and width must be divisible by patch_size")
        if not torch.isfinite(spatial_map).all():
            raise ValueError("spatial map must be finite")
        tokens = self.projection(spatial_map).flatten(2).transpose(1, 2)
        return self.norm(tokens)


class VisualConditionTokenizer(nn.Module):
    """Trainable tokenization for RGB, identity, pose, depth and edit inputs."""

    def __init__(
        self, input_dims: Mapping[str, int], output_dims: Mapping[str, int], *,
        spatial_patch_size: int = 8, max_pose_keypoints: int = 256,
        image_patch_size: int = 16, max_image_patches: int = 1024,
    ) -> None:
        super().__init__()
        allowed = {"image", "identity", "pose", "depth", "edit"}
        if set(input_dims) - allowed or set(input_dims) - set(output_dims):
            raise ValueError("visual input branches must be configured in output_dims")
        if any(value <= 0 for value in input_dims.values()):
            raise ValueError("visual input dimensions must be positive")
        modules: dict[str, nn.Module] = {}
        for name, input_dim in input_dims.items():
            output_dim = output_dims[name]
            if name == "image":
                if input_dim != 3:
                    raise ValueError("image input dimension must be 3 RGB channels")
                modules[name] = RGBImageTokenizer(
                    output_dim, patch_size=image_patch_size, max_patches=max_image_patches,
                )
            elif name == "identity":
                modules[name] = IdentityFeatureTokenizer(input_dim, output_dim)
            elif name == "pose":
                if input_dim != 3:
                    raise ValueError("pose input dimension must be 3: x, y, confidence")
                modules[name] = PoseKeypointTokenizer(output_dim, max_pose_keypoints)
            else:
                modules[name] = SpatialMapTokenizer(
                    input_dim, output_dim, patch_size=spatial_patch_size,
                )
        self.encoders = nn.ModuleDict(modules)

    def forward(self, inputs: Mapping[str, Tensor]) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        unknown = set(inputs) - set(self.encoders)
        if unknown:
            raise ValueError(f"unconfigured visual input branches: {sorted(unknown)}")
        contexts: dict[str, Tensor] = {}
        masks: dict[str, Tensor] = {}
        for name, values in inputs.items():
            encoder = self.encoders[name]
            if name == "pose":
                tokens, mask = encoder(values)  # type: ignore[misc]
                masks[name] = mask
            else:
                tokens = encoder(values)
            contexts[name] = tokens
        return contexts, masks
