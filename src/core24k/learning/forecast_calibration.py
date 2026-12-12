"""Verified, append-only calibration of native action forecasts."""
from __future__ import annotations
from dataclasses import dataclass
from math import isfinite
from typing import Iterable, Mapping

@dataclass(frozen=True)
class ForecastRecord:
    forecast_id: str
    action_id: str
    predicted_utility: float
    confidence: float
    observed_value: float
    absolute_error: float

class ActionForecastCalibrator:
    """Learn forecast bias only from verified, provenance-backed execution feedback."""
    def __init__(self) -> None:
        self._pending: dict[str, dict[str, tuple[float, float]]] = {}
        self._records: list[ForecastRecord] = []
        self._completed: set[str] = set()

    def register(self, forecast_id: str, forecasts: Mapping[str, tuple[float, float]]) -> None:
        if not isinstance(forecast_id, str) or not forecast_id.strip():
            raise ValueError("forecast_id must be a non-empty string")
        if forecast_id in self._pending or forecast_id in self._completed:
            raise ValueError(f"duplicate forecast_id: {forecast_id}")
        if not isinstance(forecasts, Mapping) or not forecasts:
            raise ValueError("forecasts must be a non-empty action mapping")
        checked = {}
        for action_id, pair in forecasts.items():
            if not isinstance(action_id, str) or not action_id.strip() or not isinstance(pair, tuple) or len(pair) != 2:
                raise ValueError("each forecast must map an action ID to a (utility, confidence) tuple")
            utility, confidence = pair
            if isinstance(utility, bool) or not isinstance(utility, (int, float)) or not isfinite(float(utility)) or not -1 <= float(utility) <= 1:
                raise ValueError("forecast utility must be finite and in [-1, 1]")
            if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not isfinite(float(confidence)) or not 0 <= float(confidence) <= 1:
                raise ValueError("forecast confidence must be finite and in [0, 1]")
            checked[action_id] = (float(utility), float(confidence))
        self._pending[forecast_id] = checked

    def has_pending(self, forecast_id: str) -> bool:
        return forecast_id in self._pending

    def observe(self, forecast_id: str, *, observed_actions: Iterable[str], observed_value: float, verified: bool, provenance: str | None) -> tuple[ForecastRecord, ...]:
        if forecast_id not in self._pending:
            raise KeyError(f"unknown forecast_id: {forecast_id}")
        if verified is not True or not isinstance(provenance, str) or not provenance.strip():
            raise PermissionError("forecast calibration requires verified feedback with provenance")
        if isinstance(observed_value, bool) or not isinstance(observed_value, (int, float)) or not isfinite(float(observed_value)) or not -1 <= float(observed_value) <= 1:
            raise ValueError("observed_value must be finite and in [-1, 1]")
        actions = tuple(dict.fromkeys(observed_actions))
        if not actions or any(action not in self._pending[forecast_id] for action in actions):
            raise ValueError("observed actions must be present in the registered forecast")
        created = []
        for action in actions:
            utility, confidence = self._pending[forecast_id][action]
            record = ForecastRecord(forecast_id, action, utility, confidence, float(observed_value), abs(utility - float(observed_value)))
            self._records.append(record)
            created.append(record)
        del self._pending[forecast_id]
        self._completed.add(forecast_id)
        return tuple(created)

    def correct(self, action_id: str, utility: float, confidence: float) -> tuple[float, float]:
        history = [item for item in self._records if item.action_id == action_id]
        if not history:
            return utility, confidence
        count = len(history)
        shrinkage = count / (count + 3.0)
        bias = sum(item.predicted_utility - item.observed_value for item in history) / count
        mae = sum(item.absolute_error for item in history) / count
        return max(-1.0, min(1.0, utility - shrinkage * bias)), max(0.0, min(1.0, confidence * (1.0 - shrinkage * mae / 2.0)))

    def history(self, action_id: str | None = None) -> tuple[ForecastRecord, ...]:
        records = self._records if action_id is None else [x for x in self._records if x.action_id == action_id]
        return tuple(records)
