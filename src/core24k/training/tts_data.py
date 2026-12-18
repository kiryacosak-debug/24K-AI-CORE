"""Consent- and provenance-aware aligned TTS training batch preparation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Any

import torch
from torch import Tensor


@dataclass(frozen=True)
class TTSTrainingRecord:
    """One authorized speaker utterance with aligner-produced token features."""
    token_ids: Sequence[int]
    token_durations: Sequence[int]
    token_pitch: Sequence[float]
    token_energy: Sequence[float]
    mel_spectrogram: Tensor
    speaker_id: int
    source: str
    license_id: str
    consent_id: str
    rights_verified: bool


@dataclass(frozen=True)
class TTSTrainingBatch:
    token_ids: Tensor
    durations: Tensor
    pitch: Tensor
    energy: Tensor
    mel_targets: Tensor
    text_lengths: Tensor
    mel_lengths: Tensor
    speaker_ids: Tensor


def prepare_tts_training_batch(
    records: Sequence[TTSTrainingRecord], *,
    vocab_size: int = 259, pad_token_id: int = 256, max_text_tokens: int = 512,
    max_mel_frames: int = 4096, mel_bins: int = 80,
    max_speaker_id: int = 0,
) -> TTSTrainingBatch:
    """Pad aligned text/acoustic features after explicit speaker consent checks.

    Token durations must come from a trusted forced aligner or human-reviewed
    alignment. This function does not infer alignment from raw audio.
    """
    if not records:
        raise ValueError("at least one TTS training record is required")
    if min(vocab_size, max_text_tokens, max_mel_frames, mel_bins) <= 0 or not 0 <= pad_token_id < vocab_size or max_speaker_id < 0:
        raise ValueError("invalid TTS batch limits")
    validated = []
    for record in records:
        if not isinstance(record, TTSTrainingRecord):
            raise TypeError("records must contain TTSTrainingRecord values")
        if record.rights_verified is not True:
            raise PermissionError("TTS training requires explicit rights verification")
        if not all(isinstance(value, str) and value.strip() for value in
                   (record.source, record.license_id, record.consent_id)):
            raise ValueError("each voice record requires source, license and speaker consent provenance")
        ids = [int(x) for x in record.token_ids]
        durations = [int(x) for x in record.token_durations]
        pitch = [float(x) for x in record.token_pitch]
        energy = [float(x) for x in record.token_energy]
        count = len(ids)
        if not 1 <= count <= max_text_tokens or any(x < 0 or x >= vocab_size for x in ids) or any(x == pad_token_id for x in ids):
            raise ValueError("token IDs are empty, padded, or outside configured bounds")
        if not (len(durations) == len(pitch) == len(energy) == count):
            raise ValueError("duration, pitch and energy must align one-to-one with text tokens")
        if any(x < 1 or x > 200 for x in durations):
            raise ValueError("token durations must be between 1 and 200 frames")
        if any(not torch.isfinite(torch.tensor(x)) for x in pitch + energy):
            raise ValueError("pitch and energy features must be finite")
        mel = record.mel_spectrogram
        if not isinstance(mel, Tensor) or mel.ndim != 2 or mel.shape[1] != mel_bins:
            raise ValueError("mel target must have shape [frames, mel_bins]")
        if not 1 <= mel.shape[0] <= max_mel_frames or not bool(torch.isfinite(mel).all()):
            raise ValueError("mel target is empty, too long, or non-finite")
        if sum(durations) != mel.shape[0]:
            raise ValueError("sum of aligned token durations must equal mel frame count")
        if type(record.speaker_id) is not int or not 0 <= record.speaker_id <= max_speaker_id:
            raise ValueError("speaker_id is outside the configured speaker table")
        validated.append((ids, durations, pitch, energy, mel.detach().float().cpu(), record.speaker_id))
    batch_size = len(validated)
    text_len = max(len(row[0]) for row in validated)
    mel_len = max(row[4].shape[0] for row in validated)
    token_ids = torch.full((batch_size, text_len), pad_token_id, dtype=torch.long)
    durations_t = torch.zeros((batch_size, text_len), dtype=torch.long)
    pitch_t = torch.zeros((batch_size, text_len), dtype=torch.float32)
    energy_t = torch.zeros((batch_size, text_len), dtype=torch.float32)
    mel_t = torch.zeros((batch_size, mel_len, mel_bins), dtype=torch.float32)
    text_lengths, mel_lengths, speaker_ids = [], [], []
    for i, (ids, durations, pitch, energy, mel, speaker) in enumerate(validated):
        n, m = len(ids), mel.shape[0]
        token_ids[i, :n] = torch.tensor(ids)
        durations_t[i, :n] = torch.tensor(durations)
        pitch_t[i, :n] = torch.tensor(pitch)
        energy_t[i, :n] = torch.tensor(energy)
        mel_t[i, :m] = mel
        text_lengths.append(n)
        mel_lengths.append(m)
        speaker_ids.append(speaker)
    return TTSTrainingBatch(
        token_ids=token_ids, durations=durations_t, pitch=pitch_t, energy=energy_t,
        mel_targets=mel_t, text_lengths=torch.tensor(text_lengths),
        mel_lengths=torch.tensor(mel_lengths), speaker_ids=torch.tensor(speaker_ids),
    )


def tts_training_loss(
    predictions: dict[str, Tensor], batch: TTSTrainingBatch, *,
    mel_weight: float = 1.0, duration_weight: float = 0.1,
    pitch_weight: float = 0.1, energy_weight: float = 0.1,
) -> dict[str, Tensor]:
    """Masked multi-objective acoustic loss; no optimizer or checkpoint side effects."""
    required = {"mel", "mel_mask", "log_duration", "pitch", "energy", "text_mask"}
    if not required.issubset(predictions):
        raise ValueError("TTS predictions are missing required model outputs")
    mel = predictions["mel"]
    if mel.shape != batch.mel_targets.shape:
        raise ValueError("predicted mel and target mel shapes must match")
    frame_mask = predictions["mel_mask"]
    if frame_mask.shape != mel.shape[:2]:
        raise ValueError("mel mask shape mismatch")
    text_mask = predictions["text_mask"]
    if text_mask.shape != batch.token_ids.shape:
        raise ValueError("text mask shape mismatch")
    target_duration = torch.log1p(batch.durations.to(mel.device).float())
    duration_loss = torch.nn.functional.smooth_l1_loss(
        predictions["log_duration"][text_mask], target_duration[text_mask],
    )
    pitch_loss = torch.nn.functional.smooth_l1_loss(
        predictions["pitch"][text_mask], batch.pitch.to(mel.device)[text_mask],
    )
    energy_loss = torch.nn.functional.smooth_l1_loss(
        predictions["energy"][text_mask], batch.energy.to(mel.device)[text_mask],
    )
    mel_target = batch.mel_targets.to(mel.device)
    mel_loss = torch.nn.functional.l1_loss(mel[frame_mask], mel_target[frame_mask])
    total = mel_weight * mel_loss + duration_weight * duration_loss + pitch_weight * pitch_loss + energy_weight * energy_loss
    return {"loss": total, "mel": mel_loss, "duration": duration_loss, "pitch": pitch_loss, "energy": energy_loss}




def waveform_to_log_mel(
    waveform: Tensor, *,
    sample_rate: int = 24000, mel_bins: int = 80,
    fft_size: int = 1024, hop_length: int = 256,
    min_frequency: float = 20.0, max_frequency: float | None = None,
) -> Tensor:
    """Create deterministic log-mel targets without torchaudio or external APIs.

    Returns [frames, mel_bins]. Use the same sample rate, FFT and hop settings
    for every utterance in a training corpus and its forced aligner.
    """
    if not isinstance(waveform, Tensor) or waveform.ndim != 1 or not waveform.is_floating_point():
        raise ValueError("waveform must be a mono floating-point tensor")
    if not bool(torch.isfinite(waveform).all()):
        raise ValueError("waveform contains non-finite samples")
    if min(sample_rate, mel_bins, fft_size, hop_length) <= 0 or fft_size < hop_length or waveform.numel() < hop_length:
        raise ValueError("invalid mel settings or waveform shorter than one hop")
    nyquist = sample_rate / 2.0
    upper = nyquist if max_frequency is None else float(max_frequency)
    if not 0 <= min_frequency < upper <= nyquist:
        raise ValueError("mel frequency bounds must lie within Nyquist")
    device, dtype = waveform.device, waveform.dtype
    def hz_to_mel(value: Tensor) -> Tensor:
        return 2595.0 * torch.log10(1.0 + value / 700.0)
    def mel_to_hz(value: Tensor) -> Tensor:
        return 700.0 * (torch.pow(10.0, value / 2595.0) - 1.0)
    mel_points = torch.linspace(
        hz_to_mel(torch.tensor(min_frequency, device=device, dtype=dtype)),
        hz_to_mel(torch.tensor(upper, device=device, dtype=dtype)),
        mel_bins + 2, device=device, dtype=dtype,
    )
    hz_points = mel_to_hz(mel_points)
    frequencies = torch.linspace(0.0, nyquist, fft_size // 2 + 1, device=device, dtype=dtype)
    left = hz_points[:-2, None]
    center = hz_points[1:-1, None]
    right = hz_points[2:, None]
    rising = (frequencies[None, :] - left) / (center - left).clamp_min(1e-8)
    falling = (right - frequencies[None, :]) / (right - center).clamp_min(1e-8)
    filters = torch.minimum(rising, falling).clamp_min(0.0)
    window = torch.hann_window(fft_size, device=device, dtype=dtype)
    # Right-pad by fft-hop so N samples produce exactly floor(N / hop) frames;
    # this aligns the vocoder output length (frames * hop) with cropped audio.
    padded_waveform = torch.nn.functional.pad(waveform, (0, fft_size - hop_length))
    spectrum = torch.stft(
        padded_waveform, n_fft=fft_size, hop_length=hop_length,
        win_length=fft_size, window=window, center=False,
        return_complex=True,
    ).abs()
    mel_energy = filters @ spectrum
    return torch.log1p(mel_energy.transpose(0, 1))


def vocoder_training_loss(
    predicted_waveforms: Tensor,
    target_waveforms: Tensor,
    *,
    lengths: Tensor | None = None,
    fft_sizes: tuple[int, ...] = (256, 512, 1024),
    waveform_weight: float = 0.5,
    spectral_weight: float = 0.5,
) -> dict[str, Tensor]:
    """Waveform L1 plus multi-resolution STFT magnitude loss for vocoder training."""
    if predicted_waveforms.ndim != 2 or target_waveforms.shape != predicted_waveforms.shape:
        raise ValueError("predicted and target waveforms must share [batch, samples] shape")
    if not torch.isfinite(predicted_waveforms).all() or not torch.isfinite(target_waveforms).all():
        raise ValueError("waveforms must be finite")
    if not fft_sizes or any(type(n) is not int or n < 16 for n in fft_sizes):
        raise ValueError("fft_sizes must contain integers >= 16")
    if waveform_weight < 0 or spectral_weight < 0 or waveform_weight + spectral_weight <= 0:
        raise ValueError("vocoder loss weights must be non-negative and not both zero")
    batch, samples = predicted_waveforms.shape
    if lengths is None:
        lengths = torch.full((batch,), samples, dtype=torch.long, device=predicted_waveforms.device)
    if lengths.shape != (batch,) or bool((lengths < max(fft_sizes)).any()) or bool((lengths > samples).any()):
        raise ValueError("each waveform length must cover the largest FFT and fit the padded tensor")
    waveform_terms, spectral_terms = [], []
    for index in range(batch):
        length = int(lengths[index].item())
        prediction = predicted_waveforms[index, :length]
        target = target_waveforms[index, :length]
        waveform_terms.append(torch.nn.functional.l1_loss(prediction, target))
        for fft_size in fft_sizes:
            hop = max(1, fft_size // 4)
            window = torch.hann_window(fft_size, device=prediction.device, dtype=prediction.dtype)
            pred_spec = torch.stft(prediction, n_fft=fft_size, hop_length=hop,
                                   win_length=fft_size, window=window, return_complex=True,
                                   center=False).abs()
            target_spec = torch.stft(target, n_fft=fft_size, hop_length=hop,
                                     win_length=fft_size, window=window, return_complex=True,
                                     center=False).abs()
            spectral_terms.append(torch.nn.functional.l1_loss(
                torch.log1p(pred_spec), torch.log1p(target_spec),
            ))
    waveform_loss = torch.stack(waveform_terms).mean()
    spectral_loss = torch.stack(spectral_terms).mean()
    total = waveform_weight * waveform_loss + spectral_weight * spectral_loss
    return {"loss": total, "waveform": waveform_loss, "multi_resolution_stft": spectral_loss}
