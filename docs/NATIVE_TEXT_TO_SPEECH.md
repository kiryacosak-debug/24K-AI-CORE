# Native 24K Text-to-Speech

## Architecture

`models/text_to_speech.py` provides two trainable native modules:

- `NativeTextToMel`: native byte-BPE token embeddings, speaker conditioning,
  text transformer, duration/pitch/energy predictors, length regulation,
  acoustic transformer decoder and mel projection.
- `NativeMelVocoder`: trainable convolutional upsampling network mapping
  mel frames to normalized mono waveform samples.

The stack uses no paid speech API and contains no pretrained voice weights.
It is an architecture, not a trained or production voice. Both modules default
to not-ready; synthesis refuses until a compatible checkpoint is loaded and
explicitly approved.

## Data preparation and training

`training/tts_data.py` provides:

- `waveform_to_log_mel`: deterministic torch STFT and triangular mel filters.
  Defaults: 24 kHz, 80 mel bins, 1024-point FFT, 256-sample hop. Right padding
  makes the number of frames exactly `floor(samples / hop_length)`, matching
  the vocoder's output length. Training waveform targets must be cropped to
  `mel_frames * hop_length` samples.
- `prepare_tts_training_batch`: pads text/acoustic sequences and requires
  source, license, explicit speaker consent and rights attestation. Text IDs
  must use the native byte-BPE vocabulary, include BOS/EOS consistently, and
  exclude PAD inside each utterance. Per-token durations, pitch and energy
  must align with the tokens. Durations must sum to the mel frame count.
- `tts_training_loss`: masked mel reconstruction plus log-duration, pitch
  and energy objectives.
- `vocoder_training_loss`: waveform L1 plus multi-resolution STFT loss.

`training/tts_training.py` exposes guarded `train_tts_step` and
`train_vocoder_step` optimizer steps with finite-loss checks and gradient
clipping. The caller supplies authorized, aligned batches and optimizers.
These are training steps, not a finished corpus pipeline, distributed trainer,
or evidence of trained voice quality.

## Checkpoints and serving

`models/tts_checkpoint.py` saves atomic checkpoints containing state
dictionaries, architecture revisions/configuration, tokenizer and audio
configuration, dataset provenance, consent references and authorized speaker
IDs. Loading uses PyTorch `weights_only=True`, exact architecture/config
matching, strict state-dict loading and an explicit approval record. Models
remain not-ready until every gate succeeds.

`load_native_speech_synthesis_service` builds the serving object from an
approved checkpoint and matching native tokenizer. The authenticated gateway
accepts `POST /v1/cognition/speech/generate` only when deployment injects
that service. It verifies private-profile access and returns mono 16-bit WAV
with private, no-store headers. The CORE UI provides text input, authorized
speaker ID, pace, pitch and energy controls, and explicit playback. An optional
“Generate audio for CORE replies automatically” setting also connects speech
to text and audio conversation responses; playback remains user-initiated.

No trained checkpoint, approved voice, or voice dataset is supplied by the
repository. Until deployment supplies those assets, the endpoint reports that
native speech synthesis is unavailable. The UI cannot turn random weights into
a voice.

## Consent and limitations

A speaker ID is a model-local index, not proof of identity or consent. Rights
and consent fields are provenance attestations and must be checked against
actual authorization records by the data owner. Voice likeness may only be
trained and served with documented authorization. No unauthorized voice
impersonation is supported.


## Held-out acoustic evaluation

`training/tts_evaluation.py` evaluates an already approved acoustic checkpoint
on an aligned, provenance-validated held-out batch. It reports masked mel MAE,
duration prediction MAE in frames, pitch MAE and energy MAE, with distinct
training/evaluation dataset IDs and a deterministic SHA-256 report ID.
Objective thresholds are supplied by the operator.

The quality gate requires both the objective thresholds and an explicit
`human_review_passed` decision. The evaluator does not measure subjective
naturalness, intelligibility, emotional appropriateness or speaker similarity;
reviewers must assess those independently, including consent/speaker scope.
The report does not train, promote or enable a voice checkpoint.
