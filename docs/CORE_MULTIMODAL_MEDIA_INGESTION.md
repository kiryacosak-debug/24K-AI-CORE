# CORE Multimodal Media Ingestion

This document describes the byte-to-native-memory ingestion boundary added for
images, PCM audio, and video clips.

## Shared guarantees

All three entry points are methods on `NativeCognitiveSystem` and delegate to
`ingest_experience`. They therefore retain the existing authenticated tenant
scope, explicit source/license provenance, rights assertion, tokenizer,
vocabulary/sequence checks, and persistent associative-memory path.

The caller must supply `rights_verified=True` only after independently
confirming that the submitted media may be processed. CORE does not determine
copyright ownership or validate a license against an external registry.

## Images

`ingest_image_experience` accepts image bytes and a textual description. It
uses the existing `ImageSanitizer` to enforce byte/dimension/pixel limits,
reject unsupported or animated formats, correct EXIF orientation, and strip
metadata. It creates a bounded square RGB tensor in [0,1] and routes it to the
active model's native vision encoder through `ingest_experience(images=...)`.

## Audio

`ingest_audio_experience` accepts uncompressed PCM WAV bytes and a description.
`AudioPreprocessor` enforces byte/duration/sample-rate/channel limits, decodes
8/16/24/32-bit PCM, downmixes to mono, and resamples to 16 kHz float32. The
waveform is passed to the native audio encoder through
`ingest_experience(audio_waveforms=...)`.

Install the optional audio dependency with `pip install .[audio]`. This path
produces acoustic representations; it is not speech transcription, speaker
identification, or text-to-speech.

## Video

`ingest_video_experience` accepts video container bytes and a description.
`VideoPreprocessor` uses the optional OpenCV runtime to enforce byte/duration
limits, sample a fixed number of evenly spaced frames, resize/pad them to a
bounded RGB canvas, and create a float32 tensor in [0,1]. The clip is passed to
the native video encoder through `ingest_experience(video_clips=...)`.

Install the optional video decoder through `pip install .[vision]`. This path
extracts visual-temporal information only; it does not extract or transcribe
the video's audio track.

## Operational boundaries

- Image/audio/video decoding requires the corresponding optional dependencies.
- Media bytes are supplied by the caller; these modules do not fetch URLs.
- Temporary video files are removed after decoding.
- Model weights must be trained and loaded for meaningful semantic perception.
- The active model must expose the corresponding native encoder.
- This change connects media preprocessing to the existing memory path; it does
  not claim production deployment or validated perceptual quality.


## Envelope contract hardening

The canonical message envelope now rejects boolean-as-integer dimensions and media limits, non-finite video frame rates, malformed timezone values, unsupported segment instances, and non-mapping metadata. Conversation schema versions must be exact integers. This strengthens the shared protocol boundary; document parsing, timestamped audio segments, synchronized audio/video tracks and compatibility negotiation remain separate integration work.


## Rights-cleared dataset and batch hardening
Visual feature records now enforce bounded IDs and tensor element budgets; video records enforce bounded frame, pixel and tensor budgets. Multimodal datasets cap record counts, and collation rejects oversized batches, non-tensor fields and inconsistent shape/dtype combinations. DataLoader configuration requires exact boolean shuffle and a signed 64-bit seed.


## Bounded document text extraction
Added local in-memory extraction for UTF-8 text/Markdown, PDF and DOCX. The parser enforces upload, page, archive-entry, decompressed-size, XML and extracted-character budgets; rejects encrypted PDFs/DOCX entries, unsafe ZIP paths, duplicate entries and XML entity/doctype declarations; it never fetches URLs or opens caller-supplied paths. PDF extraction requires the optional pypdf dependency. This produces text, not OCR for scanned pages or semantic understanding.


## Synchronized audio/video timeline contracts
Added immutable timestamped audio chunk and video frame records plus a synchronized timeline validator. It enforces ten-minute track bounds, ordered/non-overlapping audio, ordered unique video frames, bounded sync tolerance and explicit gaps; nearest-frame lookup returns no match outside tolerance. This is a timing/alignment contract, not an audio/video decoder or trained audiovisual model.


## Document-to-memory route
`NativeCognitiveSystem.ingest_document_experience` now applies the local bounded text/PDF/DOCX extractor and forwards extracted text into the existing authorized, rights-verified tenant memory ingestion path. The caller must provide source, license and explicit rights confirmation. Oversized content can still be rejected by the active language model's context limit; scanned PDFs require a separate OCR capability.


## Envelope tool/media metadata hardening
Video segments now require immutable typed frame tuples; audio segments require an explicit AudioTask; document MIME/filename metadata is bounded; assistant tool-call proposals must contain finite valid JSON objects and remain proposals only. Tool proposal payloads are not authorization and are never executed by the envelope layer.


## Message-bound synchronized timeline

The canonical MultimodalMessage can carry an optional SynchronizedMediaTimeline. When present, each populated track must resolve to exactly one corresponding audio or video segment in the same message. Audio chunks are constrained to the message audio asset; timestamped video frames must match the message video's immutable frame references and timestamps. Declared media durations bound the timeline. This closes the contract-level link between message segments and synchronized tracks; it does not decode media or prove audiovisual synchronization quality.



## Context-safe long-document ingestion

`NativeCognitiveSystem.ingest_document_experiences` adds a multi-result path for long text, PDF and DOCX documents while preserving the existing singular API. It validates the authenticated tenant and explicit rights/provenance inputs, uses the same bounded local extractor, and splits extracted text into ordered experiences that fit the active model context. Chunk sizing uses a monotonic UTF-8 byte upper bound for the byte-level BPE tokenizer, reserves BOS/EOS positions, and verifies the final encoded length. Each chunk receives a deterministic ID derived from the parent entry, source-document SHA-256 and character offsets; a hard 4,096-chunk ceiling prevents unbounded ingestion. This is source-level behavior only: no tests, document ingestion, OCR, CI or deployment were run.


### Document-ingestion preflight

Before writing any chunk, the multi-document path now confirms that durable associative memory is configured, the active model exposes valid context and vocabulary limits, and model parameters are initialized. Every chunk is tokenized and checked against both the context window and vocabulary before the first persistence call. This prevents predictable configuration/tokenizer errors from leaving a partially ingested document; runtime storage failures can still require an idempotent retry.


### Shared experience-ingestion preflight

The common `ingest_experience` entry point now validates consolidation metadata (finite salience/confidence in [0,1], positive integer support count and boolean protection), the active model's vocabulary/context declarations and initialized parameter availability before encoding. Tokenizer output must contain only exact integer IDs within the active vocabulary, including a non-negative lower bound. Caller-provided attention masks must be tensors with the exact generated input shape before device conversion. These checks protect direct text and multimodal experience callers, not only the long-document path. No tests, inference or persistence operations were run.


## Authenticated document-to-memory API

The gateway now exposes `POST /v1/cognition/memory/documents` as a multipart upload for bounded text, Markdown, PDF and DOCX ingestion. It resolves the cognitive system from the authenticated principal, requires explicit rights attestation plus source/license metadata, caps the read at 100 MiB, checks the declared MIME type against the supported set, and uses a tenant/source/license/content-digest-derived parent ID for deterministic retries. The request returns only the document ID, processed chunk count and status; it does not expose extracted content or internal memory vectors.

The local extractor additionally checks text/PDF/DOCX signatures, rejects binary NULs in plain text, rejects DOCX symlinks and unsupported/encrypted compression entries, applies a per-entry compression-ratio ceiling, and counts PDF/DOCX extracted characters incrementally to avoid repeated whole-list scans. Long-document ingestion validates timestamp, salience and confidence before the first persistence call and reuses one normalized timestamp across all chunks. This is source-level wiring only; no upload, inference, memory write, tests, CI or deployment were run.


## Document gateway resource and event-loop hardening (2026-12-23)
- The authenticated document route now rejects oversized multipart files early when parsed size is available, while retaining the bounded 100 MiB read as the authoritative cap.
- It validates finite [0,1] salience/confidence and normalized control-character-free source/license metadata before parsing; it closes the multipart temporary file immediately after the bounded read.
- Synchronous extraction/tokenization/memory ingestion now runs in Starlette's worker thread pool so CPU-heavy document work does not block the async gateway event loop. Tenant binding, deterministic IDs, rights attestation and sanitized HTTP error mapping remain intact.
- Source-only implementation. No uploads, inference, memory writes, tests, CI or deployment were run.


## Document upload boundary hardening (2026-12-23)
- The authenticated document route now validates raw MIME metadata length/control characters, allowlisted normalized MIME, optional filename length/control characters, and the exact type/range of Starlette's parsed size before reading.
- It compares the bounded body length with parsed upload size when available and closes the multipart spool in a finally block on success, validation rejection, or processing failure.
- Filename metadata is validated but never used as a filesystem path. The parser still verifies PDF/DOCX signatures and applies extraction budgets. No tests, file uploads, memory writes, CI or deployment were run.


## Final document-ingestion hardening (2026-12-23)
- Corrected the upload route's exception ordering so RuntimeError is translated to HTTP 503 before the single cleanup finally block; the multipart spool is closed exactly once on every exit path.
- DOCX ZIP entry names now reject NUL bytes and all backslashes in addition to absolute/traversal paths.
- DOCX packages must include both [Content_Types].xml and word/document.xml, and every bounded ZIP member is CRC-checked before document XML extraction.
- These checks strengthen malformed-package rejection; they do not make ingestion atomic or replace rights verification. No tests, CI, upload, inference or deployment were run.
