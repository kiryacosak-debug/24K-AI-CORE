# Typed Multimodal Conversation Envelope

CORE now has a single typed message boundary for text, image, sampled video
frames, audio, documents, and structured tool exchanges.

## Design choices

- Media is referenced by opaque private asset IDs plus MIME type and SHA-256;
  the envelope does not fetch arbitrary URLs or open paths.
- Video is represented as ordered timestamped frame references. Frame sampling,
  decoding, resizing and temporal feature extraction are processor responsibilities.
- Audio carries task intent (transcribe/perceive/generate) and optional sample
  metadata. ASR, VAD, diarization and audio encoders remain pluggable processors.
- Tool calls are explicitly proposals from the assistant. The envelope never
  authorizes or executes them; a separate policy gate must validate tenant,
  permission, schema, sandbox and confirmation requirements.
- Conversation and message IDs are tenant-scoped and validated at construction.
- The schema is versioned and dependency-free.

## Not yet implemented

This is a validated transport/data contract, not a trained vision/audio model,
media decoder, OCR engine, speech recognizer or tool sandbox. The next adapters
must resolve asset IDs through the tenant-authorized private asset store and
produce normalized processor outputs without allowing model-originated URLs or
paths to bypass that authorization.
