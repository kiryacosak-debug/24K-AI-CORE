"""Native convolutional KL autoencoder for the 24K latent image space.

This is a train-from-scratch baseline. It defines its own latent distribution and
is intended to pair with FlowDiT; it is not pretrained and quality depends on data
and compute used for training.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


def _groups(channels: int) -> int:
    for candidate in (32, 16, 8, 4, 2):
        if channels % candidate == 0:
            return candidate
    return 1


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(_groups(in_channels), in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(_groups(out_channels), out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, value: Tensor) -> Tensor:
        hidden = self.conv1(torch.nn.functional.silu(self.norm1(value)))
        hidden = self.conv2(torch.nn.functional.silu(self.norm2(hidden)))
        return self.skip(value) + hidden


@dataclass(frozen=True)
class LatentAutoencoderOutput:
    reconstruction: Tensor
    latents: Tensor
    posterior_mean: Tensor
    posterior_logvar: Tensor


class NativeLatentAutoencoder(nn.Module):
    """Eightfold spatial-compression RGB variational autoencoder."""

    architecture_id = "24k-native-kl-autoencoder"
    architecture_revision = "1"

    def __init__(self, *, latent_channels: int = 16, base_channels: int = 64) -> None:
        super().__init__()
        if latent_channels < 1 or base_channels < 8:
            raise ValueError("latent_channels must be positive and base_channels at least eight")
        self.latent_channels = latent_channels
        self.spatial_downsample_factor = 8
        c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4
        self.encoder = nn.Sequential(
            nn.Conv2d(3, c1, 3, padding=1),
            ResidualBlock(c1, c1),
            nn.Conv2d(c1, c1, 4, stride=2, padding=1),
            ResidualBlock(c1, c2),
            nn.Conv2d(c2, c2, 4, stride=2, padding=1),
            ResidualBlock(c2, c3),
            nn.Conv2d(c3, c3, 4, stride=2, padding=1),
            ResidualBlock(c3, c3),
            nn.GroupNorm(_groups(c3), c3),
            nn.SiLU(),
        )
        self.to_statistics = nn.Conv2d(c3, latent_channels * 2, 1)
        self.from_latents = nn.Conv2d(latent_channels, c3, 3, padding=1)
        self.decoder = nn.Sequential(
            ResidualBlock(c3, c3),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(c3, c2, 3, padding=1),
            ResidualBlock(c2, c2),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(c2, c1, 3, padding=1),
            ResidualBlock(c1, c1),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.GroupNorm(_groups(c1), c1),
            nn.SiLU(),
            nn.Conv2d(c1, 3, 3, padding=1),
            nn.Tanh(),
        )

    def encode(self, images: Tensor, *, sample: bool = True) -> tuple[Tensor, Tensor, Tensor]:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("images must have shape [batch,3,height,width]")
        if images.shape[-2] % 8 or images.shape[-1] % 8:
            raise ValueError("image height and width must be divisible by eight")
        if not torch.is_floating_point(images) or not bool(torch.isfinite(images).all()):
            raise ValueError("images must be finite floating point tensors")
        if bool(torch.any((images < -1) | (images > 1))):
            raise ValueError("autoencoder images must be normalized to [-1,1]")
        mean, logvar = self.to_statistics(self.encoder(images)).chunk(2, dim=1)
        logvar = logvar.clamp(-20.0, 10.0)
        latents = mean + torch.exp(0.5 * logvar) * torch.randn_like(mean) if sample else mean
        return latents, mean, logvar

    def decode(self, latents: Tensor) -> Tensor:
        if latents.ndim != 4 or latents.shape[1] != self.latent_channels:
            raise ValueError("latents must have shape [batch,latent_channels,height,width]")
        if not bool(torch.isfinite(latents).all()):
            raise ValueError("latents must be finite")
        return self.decoder(self.from_latents(latents))

    def forward(self, images: Tensor, *, sample: bool = True) -> LatentAutoencoderOutput:
        latents, mean, logvar = self.encode(images, sample=sample)
        reconstruction = self.decode(latents)
        return LatentAutoencoderOutput(reconstruction, latents, mean, logvar)
