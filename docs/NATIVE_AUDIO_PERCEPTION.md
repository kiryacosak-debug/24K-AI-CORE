# Native audio perception

The cognitive core accepts mono floating-point waveform batches through
`audio_waveforms` with shape `[batch, samples]`. The current encoder assumes
16 kHz input. Audio is transformed into learned temporal tokens and appended
to the same causal multimodal sequence used by text, images, video, semantic
graph context, and retrieved memory.

The native path is wired through:

- `NativeCognitiveCore.forward` and autoregressive `generate`;
- `encode_memory_experience`, so explicitly accepted audio experiences can
  contribute to associative-memory representations;
- `NativeCognitiveAgent.reason` and `generate`;
- authenticated `NativeCognitiveSystem.reason` and `generate`;
- the central cognitive orchestrator, through its reasoning/generation routes.

Example (caller supplies a normalized 16 kHz mono waveform):

```python
result = system.generate(
    "Describe the acoustic content.",
    context=principal_context,
    audio_waveforms=waveform_batch,
)
```

The encoder is randomly initialized with the rest of the native model unless
a trained checkpoint supplies learned weights. This establishes an audio
perception/fusion path; it does not by itself provide speech-to-text,
speaker identification, speech synthesis, or reliable sound-event recognition.
Those capabilities require appropriate objectives, labeled/paired audio data,
and training. Resampling and decoding source media remain the caller's
responsibility.


## Decoder input integrity

The WAV preprocessor accepts exact `bytes` input and requires a finite positive duration limit. This prevents boolean, NaN, and infinite configuration values from bypassing resource bounds. Source-only hardening; no audio checkpoint or live transcription readiness is implied.


## Hard resource ceilings

Audio decoding now caps configured uploads at 256 MiB, duration at one hour, and target sample rates to the supported 8–48 kHz range. The duration and byte ceilings cannot be raised beyond these hard limits by configuration.


### Absolute duration and allocation ceiling
The preprocessor now enforces a ten-minute absolute duration ceiling regardless of caller configuration and checks the resampled sample count before allocating interpolation buffers.
