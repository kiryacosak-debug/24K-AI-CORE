"""Held-out objective evaluation for the native 24K TTS acoustic model.

This measures teacher-forced acoustic reconstruction and prosody prediction.
It deliberately cannot certify naturalness, intelligibility or speaker likeness;
those require an independent human review and a separate approval record.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Any

import torch

from core24k.models.text_to_speech import NativeTextToMel
from core24k.training.tts_data import TTSTrainingBatch


@dataclass(frozen=True)
class TTSAcousticEvaluationReport:
    report_id: str
    training_dataset_id: str
    evaluation_dataset_id: str
    sample_count: int
    mel_mae: float
    duration_mae_frames: float
    pitch_mae: float
    energy_mae: float
    max_mel_mae: float
    max_duration_mae_frames: float
    max_pitch_mae: float
    max_energy_mae: float
    objective_gate_passed: bool
    human_review_passed: bool
    quality_gate_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_tts_acoustics(
    model: NativeTextToMel,
    batch: TTSTrainingBatch,
    *,
    training_dataset_id: str,
    evaluation_dataset_id: str,
    max_mel_mae: float,
    max_duration_mae_frames: float,
    max_pitch_mae: float,
    max_energy_mae: float,
    human_review_passed: bool,
) -> TTSAcousticEvaluationReport:
    """Evaluate held-out aligned speech; human review is mandatory for a quality pass."""
    if not isinstance(model, NativeTextToMel):
        raise TypeError("model must be NativeTextToMel")
    if getattr(model, "synthesis_ready", False) is not True:
        raise RuntimeError("TTS evaluation requires a verified approved acoustic checkpoint")
    if not isinstance(batch, TTSTrainingBatch):
        raise TypeError("batch must be a provenance-validated TTSTrainingBatch")
    if (
        not isinstance(training_dataset_id, str) or not training_dataset_id.strip()
        or not isinstance(evaluation_dataset_id, str) or not evaluation_dataset_id.strip()
        or training_dataset_id == evaluation_dataset_id
    ):
        raise ValueError("training and held-out evaluation dataset IDs must be distinct and non-empty")
    thresholds = (
        max_mel_mae, max_duration_mae_frames, max_pitch_mae, max_energy_mae,
    )
    if any(
        not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0
        for value in thresholds
    ):
        raise ValueError("TTS evaluation thresholds must be finite and non-negative")
    if type(human_review_passed) is not bool:
        raise TypeError("human_review_passed must be an explicit boolean")
    if batch.token_ids.ndim != 2 or batch.token_ids.shape[0] < 1 or batch.token_ids.shape[0] > 10000:
        raise ValueError("held-out TTS batch size must be between 1 and 10,000")
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            token_ids = batch.token_ids.to(device)
            speaker_ids = batch.speaker_ids.to(device)
            durations = batch.durations.to(device)
            pitch = batch.pitch.to(device)
            energy = batch.energy.to(device)
            predictions = model(
                token_ids, speaker_ids, durations=durations,
                pitch=pitch, energy=energy,
            )
            text_mask = predictions["text_mask"]
            frame_mask = predictions["mel_mask"]
            mel_target = batch.mel_targets.to(device)
            if predictions["mel"].shape != mel_target.shape:
                raise ValueError("held-out mel predictions do not match target shape")
            mel_mae = torch.abs(predictions["mel"][frame_mask] - mel_target[frame_mask]).mean()
            duration_target = torch.log1p(durations.float())
            duration_mae = torch.abs(
                torch.expm1(predictions["log_duration"][text_mask]).clamp_min(0)
                - durations.float()[text_mask]
            ).mean()
            pitch_mae = torch.abs(predictions["pitch"][text_mask] - pitch[text_mask]).mean()
            energy_mae = torch.abs(predictions["energy"][text_mask] - energy[text_mask]).mean()
            metrics = [float(value.detach().cpu().item()) for value in (
                mel_mae, duration_mae, pitch_mae, energy_mae,
            )]
    finally:
        model.train(was_training)

    if any(not math.isfinite(value) for value in metrics):
        raise RuntimeError("TTS evaluation produced non-finite metrics")
    objective_gate = all(value <= float(limit) for value, limit in zip(metrics, thresholds))
    payload = {
        "schema": "24k-tts-acoustic-evaluation-v1",
        "training_dataset_id": training_dataset_id,
        "evaluation_dataset_id": evaluation_dataset_id,
        "sample_count": int(batch.token_ids.shape[0]),
        "mel_mae": metrics[0],
        "duration_mae_frames": metrics[1],
        "pitch_mae": metrics[2],
        "energy_mae": metrics[3],
        "max_mel_mae": float(max_mel_mae),
        "max_duration_mae_frames": float(max_duration_mae_frames),
        "max_pitch_mae": float(max_pitch_mae),
        "max_energy_mae": float(max_energy_mae),
        "objective_gate_passed": objective_gate,
        "human_review_passed": human_review_passed,
        "quality_gate_passed": objective_gate and human_review_passed,
    }
    report_id = hashlib.sha256(json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")).hexdigest()
    return TTSAcousticEvaluationReport(
        report_id=report_id,
        training_dataset_id=training_dataset_id,
        evaluation_dataset_id=evaluation_dataset_id,
        sample_count=payload["sample_count"],
        mel_mae=metrics[0],
        duration_mae_frames=metrics[1],
        pitch_mae=metrics[2],
        energy_mae=metrics[3],
        max_mel_mae=float(max_mel_mae),
        max_duration_mae_frames=float(max_duration_mae_frames),
        max_pitch_mae=float(max_pitch_mae),
        max_energy_mae=float(max_energy_mae),
        objective_gate_passed=objective_gate,
        human_review_passed=human_review_passed,
        quality_gate_passed=objective_gate and human_review_passed,
    )
