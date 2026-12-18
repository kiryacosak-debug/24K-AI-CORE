"""Trainable native text-to-mel and mel-to-waveform stack for 24K CORE.

This is an untrained architecture. A voice is not usable until a consented,
speaker-scoped checkpoint has been trained and explicitly approved for serving.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class _Predictor(nn.Module):
    def __init__(self, width: int, hidden: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(width, hidden, kernel_size=3, padding=1)
        self.norm1 = nn.LayerNorm(hidden)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1)
        self.norm2 = nn.LayerNorm(hidden)
        self.output = nn.Linear(hidden, 1)

    def forward(self, x: Tensor) -> Tensor:
        x = self.norm1(self.conv1(x.transpose(1, 2)).transpose(1, 2))
        x = F.relu(x)
        x = self.norm2(self.conv2(x.transpose(1, 2)).transpose(1, 2))
        return self.output(F.relu(x)).squeeze(-1)


class NativeTextToMel(nn.Module):
    architecture_id = "24k-native-text-to-mel"
    architecture_revision = "1"

    """Duration-based non-autoregressive acoustic model.

    Inputs are native tokenizer IDs. In training, durations are supplied by an
    authorized aligner; inference predicts durations. No pretrained voice is
    embedded in this module.
    """
    def __init__(
        self, *, vocab_size: int, mel_bins: int = 80, width: int = 256,
        depth: int = 4, heads: int = 4, max_text_tokens: int = 512,
        max_mel_frames: int = 4096, pad_token_id: int = 256,
        speaker_count: int = 1,
    ) -> None:
        super().__init__()
        if min(vocab_size, mel_bins, width, depth, heads, max_text_tokens,
               max_mel_frames, speaker_count) <= 0 or width % heads:
            raise ValueError("invalid text-to-mel architecture dimensions")
        if not 0 <= pad_token_id < vocab_size:
            raise ValueError("pad_token_id must be inside vocabulary")
        self.vocab_size, self.mel_bins, self.width = vocab_size, mel_bins, width
        self.depth, self.heads = depth, heads
        self.max_text_tokens, self.max_mel_frames = max_text_tokens, max_mel_frames
        self.pad_token_id = pad_token_id
        self.token_embedding = nn.Embedding(vocab_size, width, padding_idx=pad_token_id)
        self.position = nn.Embedding(max_text_tokens, width)
        self.speaker_embedding = nn.Embedding(speaker_count, width)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=width, nhead=heads, dim_feedforward=width * 4,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=depth, enable_nested_tensor=False)
        self.duration_predictor = _Predictor(width, width)
        self.pitch_predictor = _Predictor(width, width)
        self.energy_predictor = _Predictor(width, width)
        self.pitch_embedding = nn.Linear(1, width)
        self.energy_embedding = nn.Linear(1, width)
        dec_layer = nn.TransformerEncoderLayer(
            d_model=width, nhead=heads, dim_feedforward=width * 4,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.decoder = nn.TransformerEncoder(dec_layer, num_layers=max(1, depth // 2), enable_nested_tensor=False)
        self.mel_head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, mel_bins))
        self.output_norm = nn.LayerNorm(width)
        self.synthesis_ready = False

    def _encode(self, token_ids: Tensor, speaker_ids: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if token_ids.ndim != 2 or token_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("token_ids must be an integer [batch, text_tokens] tensor")
        batch, length = token_ids.shape
        if not 1 <= length <= self.max_text_tokens:
            raise ValueError("text token length is outside configured bounds")
        if bool((token_ids < 0).any()) or bool((token_ids >= self.vocab_size).any()):
            raise ValueError("token IDs are outside vocabulary")
        if speaker_ids.shape != (batch,) or speaker_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("speaker_ids must contain one integer per batch item")
        if bool((speaker_ids < 0).any()) or bool((speaker_ids >= self.speaker_embedding.num_embeddings).any()):
            raise ValueError("speaker ID is outside configured speaker table")
        mask = token_ids != self.pad_token_id
        if not bool(mask.any(dim=1).all()):
            raise ValueError("each text sequence must contain a non-padding token")
        pos = torch.arange(length, device=token_ids.device)
        x = self.token_embedding(token_ids) + self.position(pos)[None] + self.speaker_embedding(speaker_ids)[:, None]
        x = self.encoder(x, src_key_padding_mask=~mask)
        return x, mask, self.duration_predictor(x).clamp(-5, 8), self.pitch_predictor(x)

    @staticmethod
    def _regulate(encoded: Tensor, durations: Tensor, max_frames: int) -> tuple[Tensor, Tensor]:
        if durations.shape != encoded.shape[:2] or bool((durations < 0).any()):
            raise ValueError("durations must be non-negative [batch, text_tokens]")
        rows: list[Tensor] = []
        lengths: list[int] = []
        for batch_index in range(encoded.shape[0]):
            expanded = torch.repeat_interleave(encoded[batch_index], durations[batch_index].long(), dim=0)
            if expanded.shape[0] < 1 or expanded.shape[0] > max_frames:
                raise ValueError("expanded mel length is outside configured bounds")
            rows.append(expanded)
            lengths.append(expanded.shape[0])
        padded = encoded.new_zeros((len(rows), max(lengths), encoded.shape[-1]))
        mask = torch.zeros((len(rows), max(lengths)), dtype=torch.bool, device=encoded.device)
        for i, row in enumerate(rows):
            padded[i, :row.shape[0]] = row
            mask[i, :row.shape[0]] = True
        return padded, mask

    def forward(
        self, token_ids: Tensor, speaker_ids: Tensor, *,
        durations: Tensor, pitch: Tensor, energy: Tensor,
    ) -> dict[str, Tensor]:
        encoded, text_mask, log_duration, pitch_pred = self._encode(token_ids, speaker_ids)
        if durations.shape != token_ids.shape or pitch.shape != token_ids.shape or energy.shape != token_ids.shape:
            raise ValueError("teacher-forced durations, pitch and energy must match token_ids")
        if not torch.isfinite(pitch).all() or not torch.isfinite(energy).all():
            raise ValueError("pitch and energy targets must be finite")
        frame_states, frame_mask = self._regulate(
            encoded, durations * text_mask.to(durations.dtype), self.max_mel_frames,
        )
        expanded_pitch, _ = self._regulate(pitch.unsqueeze(-1), durations * text_mask.to(durations.dtype), self.max_mel_frames)
        expanded_energy, _ = self._regulate(energy.unsqueeze(-1), durations * text_mask.to(durations.dtype), self.max_mel_frames)
        frame_states = frame_states + self.pitch_embedding(expanded_pitch) + self.energy_embedding(expanded_energy)
        decoded = self.decoder(frame_states, src_key_padding_mask=~frame_mask)
        return {
            "mel": self.mel_head(self.output_norm(decoded)),
            "mel_mask": frame_mask,
            "log_duration": log_duration,
            "pitch": pitch_pred,
            "energy": self.energy_predictor(encoded),
            "text_mask": text_mask,
        }

    @torch.inference_mode()
    def synthesize_mel(
        self, token_ids: Tensor, speaker_ids: Tensor, *,
        duration_scale: float = 1.0, pitch_scale: float = 1.0,
        energy_scale: float = 1.0,
    ) -> Tensor:
        if not self.synthesis_ready:
            raise RuntimeError("TTS requires an explicitly approved trained checkpoint")
        if not 0.5 <= duration_scale <= 2.0 or not 0.5 <= pitch_scale <= 2.0 or not 0.5 <= energy_scale <= 2.0:
            raise ValueError("voice controls must remain within bounded ranges")
        encoded, mask, log_duration, pitch = self._encode(token_ids, speaker_ids)
        durations = torch.round(torch.expm1(log_duration).clamp(min=0) * duration_scale).long()
        durations = torch.where(mask, durations.clamp(min=1, max=200), torch.zeros_like(durations))
        frames, frame_mask = self._regulate(encoded, durations, self.max_mel_frames)
        p, _ = self._regulate((pitch * pitch_scale).unsqueeze(-1), durations, self.max_mel_frames)
        e, _ = self._regulate((self.energy_predictor(encoded) * energy_scale).unsqueeze(-1), durations, self.max_mel_frames)
        frames = frames + self.pitch_embedding(p) + self.energy_embedding(e)
        return self.mel_head(self.output_norm(self.decoder(frames, src_key_padding_mask=~frame_mask)))


class NativeMelVocoder(nn.Module):
    architecture_id = "24k-native-mel-vocoder"
    architecture_revision = "1"

    """Trainable convolutional mel vocoder; outputs normalized mono audio."""
    def __init__(self, *, mel_bins: int = 80, channels: int = 256,
                 upsample_factors: tuple[int, ...] = (4, 4, 4, 4)) -> None:
        super().__init__()
        if mel_bins <= 0 or channels < 16 or not upsample_factors or any(x < 2 for x in upsample_factors):
            raise ValueError("invalid vocoder dimensions")
        self.mel_bins = mel_bins
        self.channels = channels
        self.upsample_factors = tuple(upsample_factors)
        layers: list[nn.Module] = [
            nn.Conv1d(mel_bins, channels, kernel_size=7, padding=3), nn.LeakyReLU(0.1),
        ]
        current = channels
        for factor in upsample_factors:
            next_channels = max(16, current // 2)
            layers.extend([
                nn.ConvTranspose1d(current, next_channels, kernel_size=factor * 2,
                                   stride=factor, padding=factor // 2),
                nn.LeakyReLU(0.1),
                nn.Conv1d(next_channels, next_channels, kernel_size=3, padding=1),
                nn.LeakyReLU(0.1),
            ])
            current = next_channels
        layers.extend([nn.Conv1d(current, 1, kernel_size=7, padding=3), nn.Tanh()])
        self.network = nn.Sequential(*layers)
        self.vocoder_ready = False

    def forward(self, mel: Tensor) -> Tensor:
        if mel.ndim != 3 or mel.shape[-1] != self.mel_bins:
            raise ValueError("mel must have shape [batch, frames, mel_bins]")
        if not torch.isfinite(mel).all():
            raise ValueError("mel spectrogram must be finite")
        return self.network(mel.transpose(1, 2)).squeeze(1)

    @torch.inference_mode()
    def synthesize(self, mel: Tensor) -> Tensor:
        if not self.vocoder_ready:
            raise RuntimeError("vocoder requires an explicitly approved trained checkpoint")
        return self.forward(mel)
