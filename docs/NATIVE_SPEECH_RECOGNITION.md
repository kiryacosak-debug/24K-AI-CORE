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


## Held-out evaluation

`training/speech_evaluation.py` provides deterministic evaluation for a
checkpoint that has already passed the safe loader. It computes corpus-level
word error rate (WER) and character error rate (CER) from CTC greedy
transcripts, records sample/error denominators, and hashes the canonical
report payload into a stable report ID. The evaluation dataset ID must differ
from the training dataset ID. Every held-out item must carry rights, license,
source and consent attestations; the report contains aggregate metrics, not
private transcripts.

The quality gate is an explicit comparison against operator-supplied WER/CER
thresholds. Passing those numeric thresholds is not a substitute for human
linguistic review, accent/noise/domain coverage, bias review, privacy review,
or approval by the trusted checkpoint registry. The evaluator does not train,
promote, or mark a checkpoint ready. The data owner must ensure the declared
evaluation dataset is genuinely held out and not duplicated in training.


## Checkpoint-gated WAV serving facade

`models/speech_recognition_service.py` joins the bounded PCM-WAV preprocessor to the native CTC greedy decoder. Construction requires an explicitly ready recognizer, tokenizer, blank ID, checkpoint ID and approval-record ID. The service normalizes caller-supplied WAV to mono 16 kHz, rejects invalid/non-finite recognizer output, and returns the transcript with the source audio digest and checkpoint provenance. It does not create readiness, persist audio, establish upload ownership or attest dataset rights; those remain the authenticated API and deployment responsibilities. No trained ASR weights are included.

## Authenticated gateway integration

The `/v1/cognition/audio/turn` route accepts an optional deployment-owned `speech_recognition_service_factory(context, system)`. When supplied, it delegates the uploaded WAV to the checkpoint-gated `NativeSpeechRecognitionService` and uses only its returned transcript string. The factory must resolve a tenant-bound service using that request's cognitive system and an approved checkpoint; do not share a privileged recognizer across tenants. If no factory is supplied, the existing active cognitive model's explicitly checkpoint-gated CTC path remains in use. The route does not create model readiness or supply weights.


## Dialogue routing
When no separate text message is supplied, the authenticated audio-turn route now includes the approved recognizer's transcript in the cognitive dialogue prompt, clearly labeling it as user-provided speech rather than system instructions. When a caller supplies a text message, that explicit message remains primary; the audio waveform is still passed as acoustic context. If no approved transcript is available, the route asks the cognitive system to reason only from supported acoustic representation and not invent words. Full end-to-end acceptance still requires approved weights and operator validation.


## Checkpoint tensor validation

Before any ASR weights are loaded, the checkpoint loader now validates the
complete audio-encoder and CTC-head state dictionaries: exact key coverage,
dense tensor layout, matching shapes and dtypes, and finite floating-point
values. Both state dictionaries are validated before either module is
mutated. Readiness remains false until strict loading completes.


## Recognition output integrity

The native recognition facade requires bounded checkpoint and approval identifiers, floating-point logits with a non-empty time axis and a valid CTC vocabulary dimension, and exactly one decoded string for the single input waveform. Invalid model or decoder outputs fail closed before a transcription record is returned. This is source-level validation, not evidence of trained checkpoint availability or speech accuracy.
