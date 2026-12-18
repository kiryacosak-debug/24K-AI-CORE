"""Authenticated, checkpoint-gated native speech synthesis service."""
from __future__ import annotations

from io import BytesIO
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
        if not 8000 <= sample_rate <= 48000:
            raise ValueError("sample_rate must be between 8 kHz and 48 kHz")
        if not authorized_speaker_ids or any(type(x) is not int or x < 0 for x in authorized_speaker_ids):
            raise ValueError("at least one authorized speaker ID is required")
        if not checkpoint_id.strip() or not approval_record_id.strip():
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
        if getattr(tokenizer, "TOKENIZER_ID", None) != "24k-byte-bpe-v1":
            raise ValueError("unsupported native tokenizer identity")
        if getattr(tokenizer, "vocab_size", None) != getattr(acoustic_model, "vocab_size", None):
            raise ValueError("native tokenizer vocabulary does not match acoustic checkpoint")
        if getattr(tokenizer, "PAD_ID", None) != getattr(acoustic_model, "pad_token_id", None):
            raise ValueError("native tokenizer PAD ID does not match acoustic checkpoint")
        acoustic_device = next(acoustic_model.parameters()).device
        vocoder_device = next(vocoder.parameters()).device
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
        if type(speaker_id) is not int or speaker_id not in self.authorized_speaker_ids:
            raise PermissionError("speaker is not authorized by this voice checkpoint")
        ids = self.tokenizer.encode(text.strip(), add_bos=True, add_eos=True)
        if not ids:
            raise ValueError("text produced no native tokenizer tokens")
        if len(ids) > self.acoustic_model.max_text_tokens:
            raise ValueError("text exceeds the acoustic model token limit")
        parameter = next(self.acoustic_model.parameters())
        token_ids = torch.tensor([ids], dtype=torch.long, device=parameter.device)
        speaker_ids = torch.tensor([speaker_id], dtype=torch.long, device=parameter.device)
        mel = self.acoustic_model.synthesize_mel(
            token_ids, speaker_ids, duration_scale=duration_scale,
            pitch_scale=pitch_scale, energy_scale=energy_scale,
        )
        waveform = self.vocoder.synthesize(mel).squeeze(0).float().clamp(-1.0, 1.0)
        pcm = (waveform * 32767.0).round().to(torch.int16).cpu().numpy().tobytes()
        buffer = BytesIO()
        with wave.open(buffer, "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(self.sample_rate)
            output.writeframes(pcm)
        return buffer.getvalue()
