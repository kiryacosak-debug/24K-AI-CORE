"""Verified correction replay for auditable learning from model errors.

Corrections are data records only. Adding one never mutates model weights; a
caller must deliberately include the exported examples in a later training run.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Iterable

from ..data.text_corpus import TextExample
from .feedback import Prediction, PredictionOutcome


@dataclass(frozen=True)
class CorrectionExample:
    correction_id: str
    prediction_id: str
    prompt: str
    incorrect_output: str
    corrected_output: str
    source: str
    license_id: str
    verification_provenance: str


class CorrectionReplayBuffer:
    """Append-only collection of verified, rights-cleared error corrections."""

    def __init__(self) -> None:
        self._items: dict[str, CorrectionExample] = {}
        self._prediction_ids: set[str] = set()

    def add(
        self,
        prediction: Prediction,
        outcome: PredictionOutcome,
        *,
        prompt: str,
        source: str,
        license_id: str,
        rights_verified: bool,
    ) -> CorrectionExample:
        if not isinstance(prediction, Prediction) or not isinstance(outcome, PredictionOutcome):
            raise TypeError("prediction and outcome must be typed feedback records")
        if outcome.prediction_id != prediction.prediction_id:
            raise ValueError("outcome does not belong to the supplied prediction")
        if not outcome.verified or not outcome.provenance or not outcome.provenance.strip():
            raise PermissionError("correction requires independently verified outcome provenance")
        if outcome.observed_outcome == prediction.expected_outcome:
            raise ValueError("matching prediction is not an error and cannot enter correction replay")
        for name, value in (
            ("prompt", prompt), ("source", source), ("license_id", license_id)
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if rights_verified is not True:
            raise PermissionError("correction data requires verified usage rights")
        if prediction.prediction_id in self._prediction_ids:
            raise ValueError("a prediction can contribute only one correction example")

        canonical = "\\n".join((
            prompt.strip(),
            prediction.expected_outcome.strip(),
            outcome.observed_outcome.strip(),
        ))
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        if digest in self._items:
            raise ValueError("duplicate correction content")
        item = CorrectionExample(
            correction_id=digest[:20],
            prediction_id=prediction.prediction_id,
            prompt=prompt.strip(),
            incorrect_output=prediction.expected_outcome,
            corrected_output=outcome.observed_outcome,
            source=source.strip(),
            license_id=license_id.strip(),
            verification_provenance=outcome.provenance.strip(),
        )
        self._items[digest] = item
        self._prediction_ids.add(prediction.prediction_id)
        return item

    def examples(self) -> tuple[CorrectionExample, ...]:
        return tuple(self._items[key] for key in sorted(self._items))

    def to_text_examples(self) -> tuple[TextExample, ...]:
        """Export verified corrections into the native rights-aware text dataset."""
        result: list[TextExample] = []
        for item in self.examples():
            # Train on the verified target, not on the incorrect answer as context.
            # The rejected output remains in the audit record but is not a target.
            text = (
                f"Question: {item.prompt}\n"
                f"Previous answer: {item.incorrect_output}\n"
                f"Verified correction: {item.corrected_output}"
            )
            digest = hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest()
            result.append(TextExample(
                example_id=digest[:20],
                text=text,
                content_sha256=digest,
                source=item.source,
                license_id=item.license_id,
                rights_verified=True,
            ))
        return tuple(result)

    def __len__(self) -> int:
        return len(self._items)
