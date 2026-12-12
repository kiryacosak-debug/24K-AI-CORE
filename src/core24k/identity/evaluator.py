"""Framework-free cosine evaluator for embeddings from a licensed face encoder.

This module never detects, aligns, or embeds raw images. A separately selected
face pipeline must provide normalized-or-raw feature vectors and face quality.
Thresholds must be calibrated for the chosen encoder and operating domain.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, sqrt
from statistics import mean
from typing import Sequence


Vector = Sequence[float]


def _unit(vector: Vector) -> tuple[float, ...]:
    if not vector:
        raise ValueError("embedding cannot be empty")
    values = tuple(float(value) for value in vector)
    if any(not isfinite(value) for value in values):
        raise ValueError("embedding values must be finite")
    norm = sqrt(sum(value * value for value in values))
    if norm <= 1e-12:
        raise ValueError("embedding norm must be non-zero")
    return tuple(value / norm for value in values)


def cosine_similarity(left: Vector, right: Vector) -> float:
    """Cosine similarity with strict dimension and finite-value validation."""
    a, b = _unit(left), _unit(right)
    if len(a) != len(b):
        raise ValueError("embedding dimensions must match")
    return max(-1.0, min(1.0, sum(x * y for x, y in zip(a, b))))


def build_reference_template(references: Sequence[Vector]) -> tuple[float, ...]:
    """Build a normalized centroid from multiple verified reference embeddings."""
    if not references:
        raise ValueError("at least one reference embedding is required")
    normalized = [_unit(item) for item in references]
    dimensions = {len(item) for item in normalized}
    if len(dimensions) != 1:
        raise ValueError("all reference embeddings must have the same dimension")
    centroid = tuple(mean(item[index] for item in normalized)
                     for index in range(len(normalized[0])))
    return _unit(centroid)


@dataclass(frozen=True)
class IdentityReport:
    similarity: float
    accepted: bool
    face_quality: float
    reference_count: int
    reason: str | None = None


def evaluate_identity(
    reference_embeddings: Sequence[Vector],
    candidate_embedding: Vector,
    *,
    min_similarity: float,
    face_quality: float,
    min_face_quality: float = 0.0,
) -> IdentityReport:
    """Compare one detected face embedding against a multi-view identity template.

    Similarity and quality thresholds are caller-calibrated; no universal
    threshold is assumed. A low-quality crop fails closed rather than passing
    on a potentially unreliable embedding.
    """
    for name, value in (("min_similarity", min_similarity),
                        ("face_quality", face_quality),
                        ("min_face_quality", min_face_quality)):
        if not isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be finite and in [0, 1]")
    template = build_reference_template(reference_embeddings)
    similarity = cosine_similarity(template, candidate_embedding)
    if face_quality < min_face_quality:
        return IdentityReport(similarity, False, face_quality, len(reference_embeddings),
                              "face quality below calibrated minimum")
    accepted = similarity >= min_similarity
    return IdentityReport(
        similarity, accepted, face_quality, len(reference_embeddings),
        None if accepted else "identity similarity below calibrated minimum",
    )


def evaluate_identity_sequence(
    reference_embeddings: Sequence[Vector],
    frame_embeddings: Sequence[Vector],
    *,
    min_similarity: float,
) -> tuple[float, ...]:
    """Return per-frame identity similarity scores in input frame order."""
    if not frame_embeddings:
        raise ValueError("at least one frame embedding is required")
    template = build_reference_template(reference_embeddings)
    return tuple(cosine_similarity(template, frame) for frame in frame_embeddings)
