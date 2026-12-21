"""Checkpoint-gated native audio ingest and speech transcription facade.
This joins bounded WAV normalization with an explicitly approved CTC recognizer.
It does not persist audio or infer consent on the caller behalf.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import numpy as np
import torch
from torch import nn
from core24k.data.audio_preprocessing import AudioPreprocessor, NormalizedAudio
from core24k.models.speech_recognition import ctc_greedy_decode


@dataclass(frozen=True)
class NativeAudioTranscription:
    audio_sha256: str
    duration_seconds: float
    sample_rate: int
    original_sample_rate: int
    channels: int
    transcript: str
    checkpoint_id: str
    approval_record_id: str


class NativeSpeechRecognitionService:
    """Normalize caller-provided WAV and decode with a promoted native CTC model."""
    def __init__(
        self, *, recognizer: nn.Module, tokenizer: Any, blank_id: int,
        checkpoint_id: str, approval_record_id: str,
        preprocessor: AudioPreprocessor | None = None,
    ) -> None:
        if getattr(recognizer, "speech_recognition_ready", False) is not True:
            raise ValueError("speech recognizer is not marked approved and ready")
        if not callable(getattr(tokenizer, "decode", None)):
            raise TypeError("tokenizer must provide decode(token_ids)")
        if type(blank_id) is not int or blank_id < 0:
            raise ValueError("blank_id must be a non-negative integer")
        if not isinstance(checkpoint_id, str) or not checkpoint_id.strip() or len(checkpoint_id) > 256:
            raise ValueError("checkpoint_id must be a non-empty bounded string")
        if not isinstance(approval_record_id, str) or not approval_record_id.strip() or len(approval_record_id) > 256:
            raise ValueError("approval_record_id must be a non-empty bounded string")
        self.recognizer = recognizer.eval()
        self.tokenizer = tokenizer
        self.blank_id = blank_id
        self.checkpoint_id = checkpoint_id
        self.approval_record_id = approval_record_id
        self.preprocessor = preprocessor or AudioPreprocessor()

    @torch.inference_mode()
    def transcribe_wav(self, wav_bytes: bytes) -> NativeAudioTranscription:
        audio: NormalizedAudio = self.preprocessor.normalize(wav_bytes)
        parameter = next(self.recognizer.parameters(), None)
        device = parameter.device if parameter is not None else torch.device("cpu")
        waveform = torch.from_numpy(np.array(audio.waveform, copy=True)).to(device=device)
        logits = self.recognizer(waveform.unsqueeze(0))
        if not isinstance(logits, torch.Tensor) or logits.ndim != 3 or not logits.is_floating_point():
            raise RuntimeError("approved recognizer must return floating [batch, frames, vocabulary] logits")
        if logits.shape[0] != 1 or logits.shape[1] <= 0 or logits.shape[-1] <= self.blank_id:
            raise RuntimeError("recognizer output dimensions do not match the CTC contract")
        if not bool(torch.isfinite(logits).all()):
            raise RuntimeError("recognizer returned non-finite logits")
        decoded = ctc_greedy_decode(logits, self.tokenizer, blank_id=self.blank_id)
        if not isinstance(decoded, (list, tuple)) or len(decoded) != 1 or not isinstance(decoded[0], str):
            raise RuntimeError("CTC decoder must return one transcript string per input")
        transcript = decoded[0]
        return NativeAudioTranscription(
            audio_sha256=audio.sha256, duration_seconds=audio.duration_seconds,
            sample_rate=audio.sample_rate, original_sample_rate=audio.original_sample_rate,
            channels=audio.channels, transcript=transcript,
            checkpoint_id=self.checkpoint_id, approval_record_id=self.approval_record_id,
        )
