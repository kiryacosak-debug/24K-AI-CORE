"""Native spatiotemporal visual encoder trained from video clips."""
from __future__ import annotations
import math
from dataclasses import dataclass
import torch
from torch import Tensor, nn

@dataclass(frozen=True)
class VideoPerceptionOutput:
    patch_predictions: Tensor
    frame_embeddings: Tensor
    patch_mask: Tensor

class NativeVideoPerception(nn.Module):
    """Learn video structure directly from RGB clips, without pretrained weights.

    Input clips are [B,3,T,H,W] in [0,1]. Tubelet masking learns appearance;
    a directional pair head learns which of two adjacent states comes first.
    """
    architecture_id = "24k-native-video-perception"
    architecture_revision = "1"

    def __init__(self, *, width: int = 256, depth: int = 4, heads: int = 8,
                 patch_size: int = 16, temporal_patch_size: int = 2,
                 max_frames: int = 64) -> None:
        super().__init__()
        if min(width, depth, heads, patch_size, temporal_patch_size, max_frames) <= 0 or width % heads:
            raise ValueError("dimensions must be positive and width divisible by heads")
        self.width, self.patch_size = width, patch_size
        self.temporal_patch_size, self.max_frames = temporal_patch_size, max_frames
        self.patch_embed = nn.Conv3d(3, width,
            kernel_size=(temporal_patch_size, patch_size, patch_size),
            stride=(temporal_patch_size, patch_size, patch_size))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, width))
        layer = nn.TransformerEncoderLayer(d_model=width, nhead=heads,
            dim_feedforward=width * 4, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.reconstruction_head = nn.Linear(width, 3 * temporal_patch_size * patch_size * patch_size)
        self.frame_projection = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width))
        self.temporal_order_head = nn.Sequential(
            nn.Linear(width * 2, width), nn.GELU(), nn.Linear(width, 2))
        self.next_state_head = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
        nn.init.normal_(self.mask_token, std=0.02)

    @staticmethod
    def _position(count: int, width: int, device: torch.device) -> Tensor:
        pos = torch.arange(count, device=device, dtype=torch.float32)
        half = width // 2
        freq = torch.exp(-math.log(10_000.0) *
            torch.arange(half, device=device, dtype=torch.float32) / max(half, 1))
        angles = pos[:, None] * freq[None, :]
        encoded = torch.cat((angles.sin(), angles.cos()), dim=-1)
        return torch.nn.functional.pad(encoded, (0, width - encoded.shape[-1]))[None]

    def forward(self, clips: Tensor, *, mask_ratio: float = 0.0) -> VideoPerceptionOutput:
        if clips.ndim != 5 or clips.shape[1] != 3:
            raise ValueError("clips must have shape [B,3,T,H,W]")
        if not clips.is_floating_point() or not bool(torch.isfinite(clips).all()):
            raise ValueError("clips must be finite floating point RGB tensors")
        if clips.detach().amin() < 0 or clips.detach().amax() > 1:
            raise ValueError("RGB clips must be normalized to [0,1]")
        if not 0 <= mask_ratio < 1:
            raise ValueError("mask_ratio must be in [0,1)")
        batch, _, frames, height, width = clips.shape
        pt, ps = self.temporal_patch_size, self.patch_size
        if frames % pt or height % ps or width % ps:
            raise ValueError("T,H,W must be divisible by temporal and spatial patch sizes")
        gt, gh, gw = frames // pt, height // ps, width // ps
        if gt > self.max_frames:
            raise ValueError("clip exceeds configured maximum tubelet count")
        tokens = self.patch_embed(clips).flatten(2).transpose(1, 2)
        count = tokens.shape[1]
        mask = torch.zeros((batch, count), dtype=torch.bool, device=clips.device)
        if mask_ratio:
            masked_count = min(count - 1, max(1, int(count * mask_ratio)))
            indices = torch.rand((batch, count), device=clips.device).argsort(dim=1)[:, :masked_count]
            mask.scatter_(1, indices, True)
            tokens = torch.where(mask[..., None], self.mask_token.to(tokens.dtype), tokens)
        tokens = tokens + self._position(count, self.width, clips.device).to(tokens.dtype)
        encoded = self.norm(self.encoder(tokens))
        predictions = self.reconstruction_head(encoded)
        frame = encoded.reshape(batch, gt, gh * gw, self.width).mean(dim=2)
        return VideoPerceptionOutput(predictions, self.frame_projection(frame), mask)

    def patchify(self, clips: Tensor) -> Tensor:
        batch, channels, frames, height, width = clips.shape
        pt, ps = self.temporal_patch_size, self.patch_size
        if channels != 3 or frames % pt or height % ps or width % ps:
            raise ValueError("clip dimensions do not align with configured tubelets")
        gt, gh, gw = frames // pt, height // ps, width // ps
        return clips.reshape(batch, 3, gt, pt, gh, ps, gw, ps).permute(
            0, 2, 4, 6, 3, 5, 7, 1
        ).reshape(batch, gt * gh * gw, pt * ps * ps * 3)
