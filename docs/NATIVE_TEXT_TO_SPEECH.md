# Native 24K Text-to-Speech

## Architecture

`models/text_to_speech.py` provides two trainable native modules:

- `NativeTextToMel`: native token embeddings, speaker conditioning, text transformer,
  duration/pitch/energy predictors, duration-based length regulation, acoustic
  transformer decoder and mel projection.
- `NativeMelVocoder`: trainable convolutional upsampling network that maps
  mel frames to normalized mono waveform samples.

The stack is intentionally independent of paid speech APIs and contains no
pretrained voice weights. It is an architecture, not a trained or production
voice. Both modules default to not-ready; synthesis refuses until a trusted
checkpoint-loading and approval path explicitly marks the corresponding module
ready.

## Training data and objectives

`training/tts_data.py` accepts token-aligned mel records only when source,
license, speaker consent and rights attestation are present. Per-token duration,
pitch and energy must align with the native tokenizer sequence. Durations must
sum exactly to the mel frame count and are expected from a trusted forced
aligner or human-reviewed alignment. The helper does not fabricate alignments
or infer consent.

`waveform_to_log_mel` supplies deterministic mono waveform-to-log-mel
preprocessing using the native torch STFT and triangular mel filters (24 kHz,
1024-point FFT, 256-sample hop by default). The same settings must be used by
the forced aligner and the training corpus.

`tts_training_loss` combines masked mel reconstruction, log-duration, pitch
and energy objectives. `vocoder_training_loss` combines waveform L1 and
multi-resolution STFT magnitude losses. Both are objective functions, not a
complete optimizer/checkpoint orchestration pipeline; the vocoder still needs
speaker-authorized training data and verified training before voice quality
can be claimed.

## Safety and readiness

A speaker ID is a model-local conditioning index, not proof of identity or
consent. Training records require an explicit consent reference and provenance.
Voice likeness must only be trained and served with documented authorization.
No voice cloning, speaker verification, checkpoint promotion, or user-facing
speech endpoint is enabled by these architecture files.

## Remaining integration

A later serving integration must load a compatible TTS + vocoder checkpoint,
verify architecture revision, tokenizer vocabulary, sample rate, speaker scope,
training provenance and approval metadata, then expose authenticated audio
generation and playback. Until then, CORE must not present random weights as
speech.

## Serving integration

`NativeSpeechSynthesisService` is the checkpoint-gated serving boundary. It
requires synthesis-ready acoustic and vocoder modules, checkpoint and approval
record identifiers, and an explicit allowlist of speaker IDs that exist in the
checkpoint's speaker table. It emits mono 16-bit PCM WAV at the configured sample
rate (24 kHz by default). The default vocoder upsampling product is 256 samples
per mel frame.

The authenticated gateway accepts `POST /v1/cognition/speech/generate`
when a deployment injects the approved service. The route first verifies access
to the requested private profile, then returns `audio/wav` with private,
no-store headers. The CORE web UI includes text, authorized speaker ID, pace,
pitch and energy controls plus explicit playback. Without an injected approved
checkpoint service the route returns unavailable; random model weights cannot
generate user-facing voice output.
