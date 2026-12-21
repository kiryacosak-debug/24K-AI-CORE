# Native speech synthesis — tenant-scoped deployment contract

The authenticated endpoint `POST /v1/cognition/speech/generate` can use either:

- `speech_synthesis_service_factory(context, profile)`: preferred for multi-tenant deployments. It is called only after the requested profile has been resolved through the authenticated profile repository. It must return a native `NativeSpeechSynthesisService` (or compatible object exposing `synthesize_wav` and an approved checkpoint identifier) whose checkpoint, speaker authorization and consent scope are bound to that tenant/profile.
- `speech_synthesis_service`: explicit compatibility path for a single-tenant deployment only. Do not share a static service across tenants or profiles.

The route never accepts model paths, checkpoint identifiers, speaker authorization lists, or Python import targets from the request. The factory is deployment-owned code. Missing service configuration returns unavailable; a missing/unauthorized profile or speaker fails closed.

The native service itself requires synthesis-ready acoustic and vocoder modules, a matching 24K tokenizer, an explicit allowlist of speaker IDs, and checkpoint/approval record identifiers. The route returns WAV with private/no-store caching and a checkpoint response header.

This is source integration only. It does not create ASR/TTS weights, certify voice consent, configure a deployment factory, or establish that a speech model is trained. Configure approved native acoustic/vocoder checkpoints and verify the full audio flow only after explicit acceptance approval. No tests, CI or deployment are performed as part of this change.


## Checkpoint tensor validation

The TTS loader validates both acoustic-model and vocoder state dictionaries
before mutating either module. It requires exact key coverage, dense tensors,
matching shapes and dtypes, and finite floating-point values. The acoustic
model and vocoder remain unavailable until both strict loads complete.


## Synthesis output and control validation

Synthesis controls must be finite positive values within the bounded range. Tokenizer output must contain non-negative integer IDs, and the vocoder must return a finite, non-empty mono waveform with the expected batch shape before PCM encoding. This does not supply or validate production speech checkpoints.


## Synthesis model-output integrity

The service now requires parameterized acoustic/vocoder modules on the same device, bounds tokenizer IDs to the acoustic vocabulary, validates finite non-empty mel features with the expected batch/channel shape, and caps serialized audio at ten minutes. Invalid intermediate model outputs fail closed before WAV encoding.
