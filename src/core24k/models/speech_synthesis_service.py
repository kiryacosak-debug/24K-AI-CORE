"""Authenticated, checkpoint-gated native speech synthesis service."""
from __future__ import annotations

from io import BytesIO
import math
import wave
import torch
from torch import nn


class NativeSpeechSynthesisService:
    """Synthesize WAV only from explicitly approved TTS/vocoder checkpoints.

    The caller must enforce profile ownership. This service enforces checkpoint
    readiness and an explicit allowlist of consented speaker IDs.
    """
    def __init__(
        self, *, acoustic_model: nn.Module, vocoder: nn.Module, tokenizer: object,
        sample_rate: int = 24000, authorized_speaker_ids: frozenset[int],
        checkpoint_id: str, approval_record_id: str,
    ) -> None:
        if type(sample_rate) is not int or not 8000 <= sample_rate <= 48000:
            raise ValueError("sample_rate must be an integer between 8 kHz and 48 kHz")
        if not authorized_speaker_ids or any(type(x) is not int or x < 0 for x in authorized_speaker_ids):
            raise ValueError("at least one authorized speaker ID is required")
        if (not isinstance(checkpoint_id, str) or not checkpoint_id.strip()
                or not isinstance(approval_record_id, str) or not approval_record_id.strip()):
            raise ValueError("checkpoint and approval record identifiers are required")
        if getattr(acoustic_model, "synthesis_ready", False) is not True:
            raise ValueError("acoustic checkpoint is not marked synthesis-ready")
        if getattr(vocoder, "vocoder_ready", False) is not True:
            raise ValueError("vocoder checkpoint is not marked synthesis-ready")
        speaker_table = getattr(acoustic_model, "speaker_embedding", None)
        if speaker_table is None or any(x >= speaker_table.num_embeddings for x in authorized_speaker_ids):
            raise ValueError("authorized speaker IDs must exist in the acoustic checkpoint speaker table")
        if not callable(getattr(tokenizer, "encode", None)):
            raise TypeError("tokenizer must provide encode(text)")
        if not callable(getattr(acoustic_model, "synthesize_mel", None)) or not callable(getattr(vocoder, "synthesize", None)):
            raise TypeError("acoustic model and vocoder must expose native synthesis methods")
        if getattr(tokenizer, "TOKENIZER_ID", None) != "24k-byte-bpe-v1":
            raise ValueError("unsupported native tokenizer identity")
        if getattr(tokenizer, "vocab_size", None) != getattr(acoustic_model, "vocab_size", None):
            raise ValueError("native tokenizer vocabulary does not match acoustic checkpoint")
        if getattr(tokenizer, "PAD_ID", None) != getattr(acoustic_model, "pad_token_id", None):
            raise ValueError("native tokenizer PAD ID does not match acoustic checkpoint")
        acoustic_parameter = next(acoustic_model.parameters(), None)
        vocoder_parameter = next(vocoder.parameters(), None)
        if acoustic_parameter is None or vocoder_parameter is None:
            raise ValueError("acoustic model and vocoder must contain parameters")
        acoustic_device = acoustic_parameter.device
        vocoder_device = vocoder_parameter.device
        if acoustic_device != vocoder_device:
            raise ValueError("acoustic model and vocoder must be loaded on the same device")
        acoustic_model.eval()
        vocoder.eval()
        self.acoustic_model = acoustic_model
        self.vocoder = vocoder
        self.tokenizer = tokenizer
        self.sample_rate = sample_rate
        self.authorized_speaker_ids = authorized_speaker_ids
        self.checkpoint_id = checkpoint_id
        self.approval_record_id = approval_record_id

    @torch.inference_mode()
    def synthesize_wav(
        self, text: str, *, speaker_id: int,
        duration_scale: float = 1.0, pitch_scale: float = 1.0,
        energy_scale: float = 1.0,
    ) -> bytes:
        if not isinstance(text, str) or not text.strip() or len(text) > 4000:
            raise ValueError("text must contain between 1 and 4000 characters")
        for name, value in (("duration_scale", duration_scale), ("pitch_scale", pitch_scale), ("energy_scale", energy_scale)):
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0 or value > 4:
                raise ValueError(f"{name} must be finite and between 0 and 4")
        if type(speaker_id) is not int or speaker_id not in self.authorized_speaker_ids:
            raise PermissionError("speaker is not authorized by this voice checkpoint")
        ids = self.tokenizer.encode(text.strip(), add_bos=True, add_eos=True)
        if not isinstance(ids, (list, tuple)) or not ids:
            raise ValueError("text produced no native tokenizer tokens")
        if any(type(token_id) is not int or token_id < 0 for token_id in ids):
            raise ValueError("tokenizer returned invalid token IDs")
        if any(token_id >= self.acoustic_model.vocab_size for token_id in ids):
            raise ValueError("tokenizer returned an ID outside the acoustic vocabulary")
        max_text_tokens = getattr(self.acoustic_model, "max_text_tokens", None)
        if type(max_text_tokens) is not int or max_text_tokens <= 0 or len(ids) > max_text_tokens:
            raise ValueError("text exceeds the acoustic model token limit")
        parameter = next(self.acoustic_model.parameters())
        token_ids = torch.tensor([ids], dtype=torch.long, device=parameter.device)
        speaker_ids = torch.tensor([speaker_id], dtype=torch.long, device=parameter.device)
        mel = self.acoustic_model.synthesize_mel(
            token_ids, speaker_ids, duration_scale=duration_scale,
            pitch_scale=pitch_scale, energy_scale=energy_scale,
        )
        if not isinstance(mel, torch.Tensor) or mel.ndim != 3 or mel.shape[0] != 1 or mel.shape[1] != self.acoustic_model.mel_bins or mel.shape[2] == 0:
            raise RuntimeError("acoustic model must return non-empty [1, mel_bins, frames] features")
        if not bool(torch.isfinite(mel).all()):
            raise RuntimeError("acoustic model returned non-finite mel features")
        waveform = self.vocoder.synthesize(mel)
        if not isinstance(waveform, torch.Tensor) or waveform.ndim != 2 or waveform.shape[0] != 1 or waveform.shape[1] == 0:
            raise RuntimeError("vocoder must return non-empty [1, samples] audio")
        if not bool(torch.isfinite(waveform).all()):
            raise RuntimeError("vocoder returned non-finite audio samples")
        if waveform.shape[1] > self.sample_rate * 600:
            raise RuntimeError("vocoder output exceeds the ten-minute hard duration limit")
        waveform = waveform.squeeze(0).float().clamp(-1.0, 1.0)
        pcm = (waveform * 32767.0).round().to(torch.int16).cpu().numpy().tobytes()
        buffer = BytesIO()
        with wave.open(buffer, "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(self.sample_rate)
            output.writeframes(pcm)
        return buffer.getvalue()
