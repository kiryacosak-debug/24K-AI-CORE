# Native 24K Speech Recognition

## Architecture and data

The cognitive core includes a trainable CTC projection over the native 16 kHz
audio encoder. The output vocabulary is the native 24K byte-BPE vocabulary
plus a dedicated CTC blank class. Greedy decoding collapses repeated frame
predictions and blank symbols before decoding UTF-8 text.

\`training/speech_data.py\` prepares padded mono waveforms and flat CTC
targets. Every record requires transcript, source, license, explicit consent
reference and a rights attestation. Audio must be within the configured
40-second input limit. The helper validates CTC minimum alignment length,
including repeated adjacent target tokens. It does not resample audio or
verify legal rights; upstream preprocessing and the data owner must do so.

## Training and checkpoints

\`training/speech_training.py\` provides a guarded optimizer step that
updates only the native audio encoder and CTC head. It applies finite-loss
checks and gradient clipping.

\`models/speech_checkpoint.py\` saves only the audio encoder and CTC head
with architecture revision, tokenizer identity/vocabulary, audio framing,
dataset provenance, consent references, training-step count and evaluation
report. Loading requires exact metadata and architecture matches, PyTorch
\`weights_only=True\`, an explicit approval record and a trusted
\`approval_verifier\` callback. The core's \`speech_recognition_ready\` flag
is enabled only after all checks and strict state-dict loading succeed.

## Serving status

The authenticated audio conversation route uses the CTC decoder only when a
verified checkpoint has been loaded. Until then, it processes the native audio
representation but returns no fabricated transcript. No trained recognizer or
approved checkpoint is included in the repository.
