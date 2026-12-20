"""Native trainable text encoders and rerankers for memory retrieval.

These are architectures/adapters, not pretrained models. Production use requires
operator-trained weights, independent retrieval evaluation, and approved
checkpoint promotion. No remote API or downloaded weights are used.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from core24k.auth.session import PrincipalContext, require_same_tenant
from core24k.memory.cognitive import MemoryRerankScore, UnifiedMemoryHit
from core24k.models.text_encoder import NativeTextEncoder


def _tokenize_batch(texts: Sequence[str], tokenizer: Any, model: NativeTextEncoder,
                    *, device: torch.device) -> tuple[Tensor, Tensor]:
    if not texts or len(texts) > 512:
        raise ValueError("text batch must contain 1..512 strings")
    rows: list[list[int]] = []
    for value in texts:
        if not isinstance(value, str) or not value.strip() or len(value) > 50000:
            raise ValueError("retrieval text must be bounded and non-empty")
        ids = tokenizer.encode(value)
        if not ids or len(ids) > model.max_sequence_length:
            raise ValueError("retrieval text token length is outside model bounds")
        if any(type(token) is not int or token < 0 or token >= model.vocab_size for token in ids):
            raise ValueError("tokenizer emitted an ID outside the native text vocabulary")
        if tokenizer.PAD_ID in ids:
            raise ValueError("token sequence cannot contain PAD internally")
        rows.append(ids)
    width = max(len(row) for row in rows)
    input_ids = torch.full((len(rows), width), tokenizer.PAD_ID,
                           dtype=torch.long, device=device)
    mask = torch.zeros((len(rows), width), dtype=torch.bool, device=device)
    for index, row in enumerate(rows):
        input_ids[index, :len(row)] = torch.tensor(row, dtype=torch.long, device=device)
        mask[index, :len(row)] = True
    return input_ids, mask


class NativeDenseTextEncoder:
    """Inference adapter implementing TextEmbeddingEncoder over a trained native model."""

    def __init__(self, model: NativeTextEncoder, tokenizer: Any, *,
                 checkpoint_fingerprint: str, promotion_report_sha256: str) -> None:
        for value, name in ((checkpoint_fingerprint, "checkpoint_fingerprint"),
                            (promotion_report_sha256, "promotion_report_sha256")):
            if not isinstance(value, str) or len(value) != 64 or any(
                ch not in "0123456789abcdef" for ch in value
            ):
                raise ValueError(f"{name} must be a lowercase SHA-256 digest")
        if not isinstance(model, NativeTextEncoder):
            raise TypeError("model must be NativeTextEncoder")
        if not callable(getattr(tokenizer, "encode", None)) or getattr(tokenizer, "PAD_ID", None) is None:
            raise TypeError("tokenizer must provide encode() and PAD_ID")
        if getattr(tokenizer, "vocab_size", None) != model.vocab_size:
            raise ValueError("tokenizer vocabulary does not match native text encoder")
        if tokenizer.PAD_ID != model.pad_token_id:
            raise ValueError("tokenizer PAD ID does not match native text encoder")
        self.model = model
        self.tokenizer = tokenizer
        self.dimension = model.width
        self.checkpoint_fingerprint = checkpoint_fingerprint
        self.promotion_report_sha256 = promotion_report_sha256
        self.model.eval()

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def _encode(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
        input_ids, mask = _tokenize_batch(texts, self.tokenizer, self.model, device=self.device)
        self.model.eval()
        with torch.inference_mode():
            output = self.model(input_ids, attention_mask=mask)
            vectors = F.normalize(output.pooled.float(), dim=-1)
        if not bool(torch.isfinite(vectors).all()):
            raise RuntimeError("native dense encoder returned non-finite embeddings")
        return tuple(tuple(float(v) for v in row) for row in vectors.cpu().tolist())

    def encode_query(self, text: str) -> Sequence[float]:
        return self._encode((text,))[0]

    def encode_documents(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        return self._encode(tuple(texts))


class NativeMemoryReranker(nn.Module):
    """Pairwise native-text relevance scorer with the CORE MemoryReranker API."""

    architecture_id = "24k-native-memory-reranker"
    architecture_revision = "1"

    def __init__(self, text_encoder: NativeTextEncoder, *, hidden_dim: int = 256) -> None:
        super().__init__()
        if not isinstance(text_encoder, NativeTextEncoder):
            raise TypeError("text_encoder must be NativeTextEncoder")
        if type(hidden_dim) is not int or not 16 <= hidden_dim <= 4096:
            raise ValueError("hidden_dim must be between 16 and 4096")
        self.text_encoder = text_encoder
        width = text_encoder.width
        self.scorer = nn.Sequential(
            nn.LayerNorm(width * 4),
            nn.Linear(width * 4, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, query_ids: Tensor, query_mask: Tensor,
                candidate_ids: Tensor, candidate_mask: Tensor) -> Tensor:
        if query_ids.shape[0] != candidate_ids.shape[0]:
            raise ValueError("query and candidate batches must have equal size")
        q = self.text_encoder(query_ids, attention_mask=query_mask).pooled
        d = self.text_encoder(candidate_ids, attention_mask=candidate_mask).pooled
        pair = torch.cat((q, d, q * d, torch.abs(q - d)), dim=-1)
        return self.scorer(pair).squeeze(-1)


class NativeMemoryRerankerAdapter:
    """Tenant/context-checked inference adapter; weights must be promoted externally."""

    def __init__(self, model: NativeMemoryReranker, tokenizer: Any, *,
                 checkpoint_fingerprint: str, promotion_report_sha256: str) -> None:
        for value, name in ((checkpoint_fingerprint, "checkpoint_fingerprint"),
                            (promotion_report_sha256, "promotion_report_sha256")):
            if not isinstance(value, str) or len(value) != 64 or any(
                ch not in "0123456789abcdef" for ch in value
            ):
                raise ValueError(f"{name} must be a lowercase SHA-256 digest")
        if not isinstance(model, NativeMemoryReranker):
            raise TypeError("model must be NativeMemoryReranker")
        if getattr(tokenizer, "vocab_size", None) != model.text_encoder.vocab_size:
            raise ValueError("tokenizer vocabulary does not match reranker text encoder")
        if getattr(tokenizer, "PAD_ID", None) != model.text_encoder.pad_token_id:
            raise ValueError("tokenizer PAD ID does not match reranker text encoder")
        self.model, self.tokenizer = model, tokenizer
        self.checkpoint_fingerprint = checkpoint_fingerprint
        self.promotion_report_sha256 = promotion_report_sha256
        self.model.eval()

    def rerank(self, query: str, candidates: Sequence[UnifiedMemoryHit], *,
               context_ref: str, tenant_id: str,
               context: PrincipalContext) -> Sequence[MemoryRerankScore]:
        if not isinstance(context, PrincipalContext):
            raise TypeError("authenticated PrincipalContext is required")
        require_same_tenant(tenant_id, context)
        if not isinstance(context_ref, str) or not context_ref.startswith(tenant_id + ":"):
            raise PermissionError("reranker context must be bound to the authenticated tenant")
        if not isinstance(query, str) or not query.strip() or len(query) > 4000:
            raise ValueError("reranker query must be bounded and non-empty")
        if not isinstance(candidates, Sequence) or len(candidates) > 128:
            raise ValueError("reranker accepts at most 128 candidates")
        if not candidates:
            return ()
        if any(not isinstance(item, UnifiedMemoryHit) for item in candidates):
            raise TypeError("reranker candidates must be UnifiedMemoryHit instances")
        device = next(self.model.parameters()).device
        query_ids, query_mask = _tokenize_batch(
            (query,) * len(candidates), self.tokenizer, self.model.text_encoder, device=device,
        )
        candidate_ids, candidate_mask = _tokenize_batch(
            tuple(item.content for item in candidates), self.tokenizer,
            self.model.text_encoder, device=device,
        )
        self.model.eval()
        with torch.inference_mode():
            scores = torch.sigmoid(self.model(query_ids, query_mask, candidate_ids, candidate_mask))
        if not bool(torch.isfinite(scores).all()):
            raise RuntimeError("native reranker returned non-finite scores")
        return tuple(MemoryRerankScore(index, float(score))
                     for index, score in enumerate(scores.cpu().tolist()))


@dataclass(frozen=True)
class DenseContrastiveRecord:
    query: str
    positive_document: str
    record_id: str
    source: str
    license_id: str
    consent_record_id: str
    rights_verified: bool


@dataclass(frozen=True)
class DenseContrastiveBatch:
    query_ids: Tensor
    query_mask: Tensor
    document_ids: Tensor
    document_mask: Tensor
    record_ids: tuple[str, ...]
    consent_record_ids: tuple[str, ...]


@dataclass(frozen=True)
class RerankerTrainingRecord:
    query: str
    candidate: str
    relevance: float
    record_id: str
    source: str
    license_id: str
    consent_record_id: str
    rights_verified: bool


@dataclass(frozen=True)
class RerankerTrainingBatch:
    query_ids: Tensor
    query_mask: Tensor
    candidate_ids: Tensor
    candidate_mask: Tensor
    relevance: Tensor
    record_ids: tuple[str, ...]
    consent_record_ids: tuple[str, ...]


def _validate_provenance(record: Any, seen: set[str]) -> None:
    if record.rights_verified is not True:
        raise PermissionError("retrieval training requires explicit rights verification")
    for value, name in ((record.record_id, "record_id"), (record.source, "source"),
                        (record.license_id, "license_id"),
                        (record.consent_record_id, "consent_record_id")):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"retrieval training requires {name}")
    if record.record_id in seen:
        raise ValueError("retrieval training record IDs must be unique")
    seen.add(record.record_id)


def prepare_dense_contrastive_batch(
    records: Sequence[DenseContrastiveRecord], *, tokenizer: Any,
    model: NativeTextEncoder, device: torch.device | None = None,
    max_records: int = 128,
) -> DenseContrastiveBatch:
    if not records or len(records) > max_records or len(records) < 2:
        raise ValueError("dense contrastive training requires 2..max_records pairs")
    seen: set[str] = set()
    for record in records:
        _validate_provenance(record, seen)
    target_device = device or next(model.parameters()).device
    queries, qmask = _tokenize_batch(tuple(x.query for x in records), tokenizer, model, device=target_device)
    docs, dmask = _tokenize_batch(tuple(x.positive_document for x in records), tokenizer, model, device=target_device)
    return DenseContrastiveBatch(queries, qmask, docs, dmask,
                                 tuple(x.record_id for x in records),
                                 tuple(x.consent_record_id for x in records))


def dense_contrastive_loss(
    model: NativeTextEncoder, batch: DenseContrastiveBatch, *, temperature: float = 0.07,
) -> Tensor:
    if not 0 < temperature <= 1:
        raise ValueError("temperature must be in (0,1]")
    q = F.normalize(model(batch.query_ids, attention_mask=batch.query_mask).pooled.float(), dim=-1)
    d = F.normalize(model(batch.document_ids, attention_mask=batch.document_mask).pooled.float(), dim=-1)
    logits = q @ d.transpose(0, 1) / temperature
    labels = torch.arange(q.shape[0], device=q.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def train_dense_encoder_step(
    model: NativeTextEncoder, optimizer: torch.optim.Optimizer,
    batch: DenseContrastiveBatch, *, temperature: float = 0.07,
    gradient_clip_norm: float = 1.0,
) -> Tensor:
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("optimizer must be a torch optimizer")
    if not math.isfinite(gradient_clip_norm) or gradient_clip_norm <= 0:
        raise ValueError("gradient_clip_norm must be finite and positive")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = dense_contrastive_loss(model, batch, temperature=temperature)
    if not bool(torch.isfinite(loss)):
        raise RuntimeError("dense contrastive loss is non-finite")
    loss.backward()
    parameters = [p for p in model.parameters() if p.grad is not None]
    if not parameters or any(not bool(torch.isfinite(p.grad).all()) for p in parameters):
        optimizer.zero_grad(set_to_none=True)
        raise RuntimeError("dense encoder gradients are missing or non-finite")
    torch.nn.utils.clip_grad_norm_(parameters, gradient_clip_norm, error_if_nonfinite=True)
    optimizer.step()
    return loss


def prepare_reranker_batch(
    records: Sequence[RerankerTrainingRecord], *, tokenizer: Any,
    model: NativeMemoryReranker, device: torch.device | None = None,
    max_records: int = 256,
) -> RerankerTrainingBatch:
    if not records or len(records) > max_records:
        raise ValueError("reranker training batch must contain 1..max_records records")
    seen: set[str] = set()
    for record in records:
        _validate_provenance(record, seen)
        if isinstance(record.relevance, bool) or not isinstance(record.relevance, (int, float)):
            raise ValueError("relevance must be numeric")
        if not math.isfinite(float(record.relevance)) or not 0 <= float(record.relevance) <= 1:
            raise ValueError("relevance must be finite and in [0,1]")
    target_device = device or next(model.parameters()).device
    queries, qmask = _tokenize_batch(tuple(x.query for x in records), tokenizer, model.text_encoder, device=target_device)
    candidates, cmask = _tokenize_batch(tuple(x.candidate for x in records), tokenizer, model.text_encoder, device=target_device)
    relevance = torch.tensor([float(x.relevance) for x in records], dtype=torch.float32, device=target_device)
    return RerankerTrainingBatch(queries, qmask, candidates, cmask, relevance,
                                 tuple(x.record_id for x in records),
                                 tuple(x.consent_record_id for x in records))


def reranker_training_loss(model: NativeMemoryReranker, batch: RerankerTrainingBatch) -> Tensor:
    logits = model(batch.query_ids, batch.query_mask, batch.candidate_ids, batch.candidate_mask)
    loss = F.binary_cross_entropy_with_logits(logits.float(), batch.relevance.float())
    if not bool(torch.isfinite(loss)):
        raise RuntimeError("reranker training loss is non-finite")
    return loss


def train_reranker_step(
    model: NativeMemoryReranker, optimizer: torch.optim.Optimizer,
    batch: RerankerTrainingBatch, *, gradient_clip_norm: float = 1.0,
) -> Tensor:
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("optimizer must be a torch optimizer")
    if not math.isfinite(gradient_clip_norm) or gradient_clip_norm <= 0:
        raise ValueError("gradient_clip_norm must be finite and positive")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = reranker_training_loss(model, batch)
    loss.backward()
    parameters = [p for p in model.parameters() if p.grad is not None]
    if not parameters or any(not bool(torch.isfinite(p.grad).all()) for p in parameters):
        optimizer.zero_grad(set_to_none=True)
        raise RuntimeError("reranker gradients are missing or non-finite")
    torch.nn.utils.clip_grad_norm_(parameters, gradient_clip_norm, error_if_nonfinite=True)
    optimizer.step()
    return loss
