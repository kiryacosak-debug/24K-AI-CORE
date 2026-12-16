"""Tenant-isolated durable calibration of native action forecasts."""
from __future__ import annotations

import json
import math
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Iterator

from core24k.auth.session import PrincipalContext, require_same_tenant


@dataclass(frozen=True)
class ForecastDiagnosis:
    action_id: str
    sample_count: int
    mean_predicted_utility: float
    mean_observed_value: float
    mean_bias: float
    mean_absolute_error: float
    mean_confidence: float
    calibration: str
    recommended_utility_shift: float
    confidence_penalty: float
    dominant_error_reason: str = "unspecified"
    recommended_strategy_adjustment: str = "continue_current_strategy"


@dataclass(frozen=True)
class StrategyComparisonRecord:
    comparison_id: str
    left_action: str
    right_action: str
    left_value: float
    right_value: float
    provenance: str


@dataclass(frozen=True)
class StrategyDrift:
    action_id: str
    detected: bool
    prior_preference: float
    recent_preference: float
    prior_comparisons: int
    recent_comparisons: int


@dataclass(frozen=True)
class StrategySwitchRecommendation:
    current_action: str
    recommended_action: str
    should_switch: bool
    current_recent_value: float
    recommended_recent_value: float
    evidence_count: int
    reason: str

@dataclass(frozen=True)
class ExplorationDecision:
    selected_action: str
    current_action: str
    scores: Mapping[str, float]
    risk_costs: Mapping[str, float]
    explored_alternative: bool
    reason: str


@dataclass(frozen=True)
class StrategySwitchResult:
    switch_id: str
    previous_action: str
    selected_action: str
    observed_value: float
    baseline_value: float
    rolled_back: bool
    active_action: str
    reason: str


@dataclass(frozen=True)
class ForecastRecord:
    forecast_id: str
    action_id: str
    predicted_utility: float
    confidence: float
    observed_value: float
    absolute_error: float
    error_reason: str = "unspecified"


class SQLiteActionForecastStore:
    """Atomic tenant-scoped snapshot store for pending forecasts and verified history."""

    def __init__(self, database_path: str | Path, *, timeout: float = 10.0) -> None:
        raw = str(database_path)
        if not raw or raw == ":memory:":
            raise ValueError("durable forecast storage requires a filesystem database path")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(float(timeout)) or timeout <= 0:
            raise ValueError("timeout must be positive and finite")
        self.database_path = str(Path(raw).expanduser())
        self.timeout = float(timeout)
        Path(self.database_path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS action_forecast_state (
                    tenant_id TEXT PRIMARY KEY,
                    state_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.database_path, timeout=self.timeout)
        try:
            db.execute("PRAGMA journal_mode = WAL")
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def _tenant(context: PrincipalContext) -> str:
        if not isinstance(context, PrincipalContext):
            raise TypeError("authenticated PrincipalContext is required")
        require_same_tenant(context.tenant.tenant_id, context)
        return context.tenant.tenant_id

    def load_state(self, *, context: PrincipalContext) -> dict[str, Any]:
        tenant = self._tenant(context)
        with self._connect() as db:
            row = db.execute(
                "SELECT state_json FROM action_forecast_state WHERE tenant_id = ?",
                (tenant,),
            ).fetchone()
        return json.loads(row[0]) if row else {"pending": {}, "records": [], "completed": [], "comparisons": [], "switches": [], "active_actions": {}}

    def save_state(self, state: Mapping[str, Any], *, context: PrincipalContext) -> None:
        tenant = self._tenant(context)
        payload = json.dumps(state, sort_keys=True, separators=(",", ":"), allow_nan=False)
        with self._connect() as db:
            db.execute("""
                INSERT INTO action_forecast_state (tenant_id, state_json, updated_at)
                VALUES (?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(tenant_id) DO UPDATE SET
                    state_json = excluded.state_json,
                    updated_at = CURRENT_TIMESTAMP
            """, (tenant, payload))


class ActionForecastCalibrator:
    """Learn forecast bias and failure causes only from verified execution feedback."""

    ERROR_REASONS = frozenset({
        "unspecified", "risk_underestimated", "unmodeled_transition",
        "state_mismatch", "resource_cost", "observation_incomplete", "outcome_bias",
    })
    STRATEGY_ADJUSTMENTS = {
        "risk_underestimated": "increase_risk_cost",
        "unmodeled_transition": "increase_transition_uncertainty",
        "state_mismatch": "require_state_revalidation",
        "resource_cost": "increase_resource_cost",
        "observation_incomplete": "reduce_confidence_until_observed",
        "outcome_bias": "correct_utility_bias",
        "unspecified": "continue_current_strategy_until_diagnosed",
    }

    def __init__(self, *, store: SQLiteActionForecastStore | None = None,
                 context: PrincipalContext | None = None) -> None:
        if (store is None) != (context is None):
            raise ValueError("forecast store and authenticated context must be supplied together")
        if store is not None and not all(callable(getattr(store, name, None)) for name in ("load_state", "save_state")):
            raise TypeError("store must provide load_state(context=...) and save_state(state, context=...)")
        self.store, self.context = store, context
        state = store.load_state(context=context) if store is not None else {}
        self._pending = {
            str(fid): {str(a): (float(v[0]), float(v[1])) for a, v in actions.items()}
            for fid, actions in state.get("pending", {}).items()
        }
        self._records = [ForecastRecord(**item) for item in state.get("records", [])]
        self._completed = set(state.get("completed", []))
        self._comparisons = [StrategyComparisonRecord(**item) for item in state.get("comparisons", [])]
        self._switches = {str(item["switch_id"]): dict(item) for item in state.get("switches", [])}
        self._active_actions = {str(k): str(v) for k, v in state.get("active_actions", {}).items()}

    def _persist(self) -> None:
        if self.store is None:
            return
        self.store.save_state({
            "pending": {fid: {action: list(pair) for action, pair in actions.items()}
                        for fid, actions in self._pending.items()},
            "records": [item.__dict__ for item in self._records],
            "completed": sorted(self._completed),
            "comparisons": [item.__dict__ for item in self._comparisons],
            "switches": list(self._switches.values()),
            "active_actions": self._active_actions,
        }, context=self.context)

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
            if isinstance(utility, bool) or not isinstance(utility, (int, float)) or not math.isfinite(float(utility)) or not -1 <= float(utility) <= 1:
                raise ValueError("forecast utility must be finite and in [-1, 1]")
            if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not math.isfinite(float(confidence)) or not 0 <= float(confidence) <= 1:
                raise ValueError("forecast confidence must be finite and in [0, 1]")
            checked[action_id] = (float(utility), float(confidence))
        self._pending[forecast_id] = checked
        self._persist()

    def has_pending(self, forecast_id: str) -> bool:
        return forecast_id in self._pending

    def has_completed(self, forecast_id: str) -> bool:
        return forecast_id in self._completed

    def refresh(self) -> None:
        """Reload the tenant snapshot after another worker advances its revision."""
        if self.store is None:
            return
        state = self.store.load_state(context=self.context)
        self._pending = {
            str(fid): {str(action): (float(pair[0]), float(pair[1]))
                       for action, pair in actions.items()}
            for fid, actions in state.get("pending", {}).items()
        }
        self._records = [ForecastRecord(**item) for item in state.get("records", [])]
        self._completed = set(state.get("completed", []))
        self._comparisons = [StrategyComparisonRecord(**item) for item in state.get("comparisons", [])]
        self._switches = {str(item["switch_id"]): dict(item) for item in state.get("switches", [])}
        self._active_actions = {str(key): str(value) for key, value in state.get("active_actions", {}).items()}

    def apply_verified_observation(
        self, forecast_id: str, *, observed_actions: Iterable[str],
        observed_value: float, provenance: str, error_reason: str = "unspecified",
    ) -> tuple[ForecastRecord, ...]:
        """Apply one reconciled outcome once, including across worker restarts."""
        if forecast_id in self._completed:
            return tuple(item for item in self._records if item.forecast_id == forecast_id)
        if forecast_id not in self._pending and self.store is not None:
            self.refresh()
        if forecast_id in self._completed:
            return tuple(item for item in self._records if item.forecast_id == forecast_id)
        if forecast_id not in self._pending:
            return ()
        try:
            return self.observe(
                forecast_id, observed_actions=observed_actions,
                observed_value=observed_value, verified=True,
                provenance=provenance, error_reason=error_reason,
            )
        except RuntimeError as exc:
            if "revision conflict" not in str(exc):
                raise
            self.refresh()
            if forecast_id in self._completed:
                return tuple(item for item in self._records if item.forecast_id == forecast_id)
            if forecast_id not in self._pending:
                return ()
            return self.observe(
                forecast_id, observed_actions=observed_actions,
                observed_value=observed_value, verified=True,
                provenance=provenance, error_reason=error_reason,
            )

    def observe(self, forecast_id: str, *, observed_actions: Iterable[str],
                observed_value: float, verified: bool, provenance: str | None,
                error_reason: str = "unspecified") -> tuple[ForecastRecord, ...]:
        if forecast_id not in self._pending:
            raise KeyError(f"unknown forecast_id: {forecast_id}")
        if verified is not True or not isinstance(provenance, str) or not provenance.strip():
            raise PermissionError("forecast calibration requires verified feedback with provenance")
        if isinstance(observed_value, bool) or not isinstance(observed_value, (int, float)) or not math.isfinite(float(observed_value)) or not -1 <= float(observed_value) <= 1:
            raise ValueError("observed_value must be finite and in [-1, 1]")
        if error_reason not in self.ERROR_REASONS:
            raise ValueError(f"error_reason must be one of {sorted(self.ERROR_REASONS)}")
        actions = tuple(dict.fromkeys(observed_actions))
        if not actions or any(action not in self._pending[forecast_id] for action in actions):
            raise ValueError("observed actions must be present in the registered forecast")
        created = []
        for action in actions:
            utility, confidence = self._pending[forecast_id][action]
            created.append(ForecastRecord(
                forecast_id, action, utility, confidence, float(observed_value),
                abs(utility - float(observed_value)), error_reason,
            ))
        # Persist the complete transition before mutating live state.
        next_pending = dict(self._pending)
        del next_pending[forecast_id]
        next_records = [*self._records, *created]
        next_completed = {*self._completed, forecast_id}
        if self.store is not None:
            self.store.save_state({
                "pending": {fid: {a: list(pair) for a, pair in values.items()}
                            for fid, values in next_pending.items()},
                "records": [item.__dict__ for item in next_records],
                "completed": sorted(next_completed),
                "comparisons": [item.__dict__ for item in self._comparisons],
                "switches": list(self._switches.values()),
                "active_actions": self._active_actions,
            }, context=self.context)
        self._pending, self._records, self._completed = next_pending, next_records, next_completed
        return tuple(created)

    def correct(self, action_id: str, utility: float, confidence: float) -> tuple[float, float]:
        history = [item for item in self._records if item.action_id == action_id]
        if not history:
            return utility, confidence
        count = len(history)
        shrinkage = count / (count + 3.0)
        bias = sum(item.predicted_utility - item.observed_value for item in history) / count
        mae = sum(item.absolute_error for item in history) / count
        strategy_reasons = {"risk_underestimated", "unmodeled_transition", "state_mismatch", "observation_incomplete"}
        reason_rate = sum(item.error_reason in strategy_reasons for item in history) / count
        reason_penalty = 0.2 * shrinkage * reason_rate
        calibrated_confidence = confidence * (1.0 - shrinkage * mae / 2.0) * (1.0 - reason_penalty)
        return max(-1.0, min(1.0, utility - shrinkage * bias)), max(0.0, min(1.0, calibrated_confidence))

    def observe_alternative_outcomes(
        self, comparison_id: str, *, observed_values: Mapping[str, float],
        verified: bool, provenance: str,
    ) -> tuple[StrategyComparisonRecord, ...]:
        """Learn pairwise action preference only from verified, sourced alternatives."""
        if not isinstance(comparison_id, str) or not comparison_id.strip():
            raise ValueError("comparison_id must be non-empty")
        if any(item.comparison_id == comparison_id for item in self._comparisons):
            raise ValueError(f"duplicate comparison_id: {comparison_id}")
        if verified is not True or not isinstance(provenance, str) or not provenance.strip():
            raise PermissionError("alternative outcomes require verified feedback and provenance")
        if not isinstance(observed_values, Mapping) or len(observed_values) < 2:
            raise ValueError("at least two observed action outcomes are required")
        checked = {}
        for action_id, raw_value in observed_values.items():
            if not isinstance(action_id, str) or not action_id.strip():
                raise ValueError("action IDs must be non-empty")
            if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)) or not math.isfinite(float(raw_value)) or not -1.0 <= float(raw_value) <= 1.0:
                raise ValueError("observed action values must be finite and in [-1, 1]")
            checked[action_id] = float(raw_value)
        actions = sorted(checked)
        created = []
        for index, left in enumerate(actions):
            for right in actions[index + 1:]:
                created.append(StrategyComparisonRecord(
                    comparison_id, left, right, checked[left], checked[right], provenance,
                ))
        next_records = [*self._comparisons, *created]
        if self.store is not None:
            self.store.save_state({
                "pending": {fid: {a: list(pair) for a, pair in values.items()} for fid, values in self._pending.items()},
                "records": [item.__dict__ for item in self._records],
                "completed": sorted(self._completed),
                "comparisons": [item.__dict__ for item in next_records],
                "switches": list(self._switches.values()),
                "active_actions": self._active_actions,
            }, context=self.context)
        self._comparisons = next_records
        return tuple(created)

    def pairwise_preference(self, action_id: str, *, minimum_comparisons: int = 2) -> tuple[float, int]:
        """Return smoothed win-rate and pair count for an action versus alternatives."""
        if isinstance(minimum_comparisons, bool) or not isinstance(minimum_comparisons, int) or minimum_comparisons < 1:
            raise ValueError("minimum_comparisons must be a positive integer")
        wins = losses = 0
        for item in self._comparisons:
            if item.left_action == action_id:
                wins += item.left_value > item.right_value
                losses += item.left_value < item.right_value
            elif item.right_action == action_id:
                wins += item.right_value > item.left_value
                losses += item.right_value < item.left_value
        count = wins + losses
        if count < minimum_comparisons:
            return 0.5, count
        return (wins + 1.0) / (count + 2.0), count

    def strategy_drift(
        self, action_id: str, *, recent_window: int = 5,
        minimum_comparisons: int = 3, decline_threshold: float = 0.20,
    ) -> StrategyDrift:
        """Detect a meaningful recent decline against the action's earlier outcomes."""
        if not isinstance(action_id, str) or not action_id.strip():
            raise ValueError("action_id must be a non-empty string")
        if isinstance(recent_window, bool) or not isinstance(recent_window, int) or recent_window < 1:
            raise ValueError("recent_window must be a positive integer")
        if isinstance(minimum_comparisons, bool) or not isinstance(minimum_comparisons, int) or minimum_comparisons < 1:
            raise ValueError("minimum_comparisons must be a positive integer")
        if isinstance(decline_threshold, bool) or not isinstance(decline_threshold, (int, float)) or not math.isfinite(float(decline_threshold)) or not 0.0 < float(decline_threshold) <= 1.0:
            raise ValueError("decline_threshold must be finite and in (0, 1]")
        grouped: dict[str, list[StrategyComparisonRecord]] = {}
        for item in self._comparisons:
            if item.left_action == action_id or item.right_action == action_id:
                grouped.setdefault(item.comparison_id, []).append(item)
        observations = []
        for records in grouped.values():
            wins = losses = 0
            for item in records:
                own = item.left_value if item.left_action == action_id else item.right_value
                other = item.right_value if item.left_action == action_id else item.left_value
                wins += own > other
                losses += own < other
            count = wins + losses
            if count:
                observations.append(wins / count)
        recent = observations[-recent_window:]
        prior = observations[:-recent_window]
        prior_mean = sum(prior) / len(prior) if prior else 0.5
        recent_mean = sum(recent) / len(recent) if recent else 0.5
        detected = (
            len(prior) >= minimum_comparisons
            and len(recent) >= minimum_comparisons
            and prior_mean - recent_mean >= float(decline_threshold)
        )
        return StrategyDrift(
            action_id=action_id, detected=detected,
            prior_preference=prior_mean, recent_preference=recent_mean,
            prior_comparisons=len(prior), recent_comparisons=len(recent),
        )

    def recommend_strategy_switch(
        self, current_action: str, candidates: Iterable[str], *,
        recent_window: int = 5, minimum_comparisons: int = 3,
        minimum_improvement: float = 0.15,
    ) -> StrategySwitchRecommendation:
        """Recommend a switch only when recent verified comparisons support it."""
        if not isinstance(current_action, str) or not current_action.strip():
            raise ValueError("current_action must be a non-empty string")
        candidate_ids = tuple(dict.fromkeys(candidates))
        if not candidate_ids or any(not isinstance(item, str) or not item.strip() for item in candidate_ids):
            raise ValueError("candidates must contain non-empty action IDs")
        if current_action not in candidate_ids:
            candidate_ids = (current_action, *candidate_ids)
        if isinstance(recent_window, bool) or not isinstance(recent_window, int) or recent_window < 1:
            raise ValueError("recent_window must be a positive integer")
        if isinstance(minimum_comparisons, bool) or not isinstance(minimum_comparisons, int) or minimum_comparisons < 1:
            raise ValueError("minimum_comparisons must be a positive integer")
        if isinstance(minimum_improvement, bool) or not isinstance(minimum_improvement, (int, float)) or not math.isfinite(float(minimum_improvement)) or not 0.0 <= float(minimum_improvement) <= 2.0:
            raise ValueError("minimum_improvement must be finite and in [0, 2]")
        grouped: dict[str, list[StrategyComparisonRecord]] = {}
        for record in self._comparisons:
            if record.left_action in candidate_ids or record.right_action in candidate_ids:
                grouped.setdefault(record.comparison_id, []).append(record)
        recent_groups = list(grouped.values())[-recent_window:]
        scores: dict[str, list[float]] = {item: [] for item in candidate_ids}
        for records in recent_groups:
            for record in records:
                if record.left_action in scores:
                    scores[record.left_action].append(record.left_value)
                if record.right_action in scores:
                    scores[record.right_action].append(record.right_value)
        means = {key: sum(values) / len(values) for key, values in scores.items() if len(values) >= minimum_comparisons}
        current_value = means.get(current_action, 0.0)
        alternatives = {key: value for key, value in means.items() if key != current_action}
        if not alternatives:
            return StrategySwitchRecommendation(
                current_action, current_action, False, current_value, current_value,
                len(scores.get(current_action, ())), "insufficient_recent_verified_evidence",
            )
        best_action, best_value = max(alternatives.items(), key=lambda item: (item[1], item[0]))
        current_count = len(scores.get(current_action, ()))
        best_count = len(scores.get(best_action, ()))
        should_switch = (
            current_count >= minimum_comparisons
            and best_count >= minimum_comparisons
            and best_value - current_value >= float(minimum_improvement)
        )
        return StrategySwitchRecommendation(
            current_action, best_action if should_switch else current_action,
            should_switch, current_value, best_value,
            min(current_count, best_count),
            "recent_verified_outcomes_favor_alternative" if should_switch
            else "no_material_recent_improvement",
        )

    def strategy_cost(self, action_id: str) -> float:
        """Return a bounded planning penalty from verified errors and pairwise losses."""
        history = [item for item in self._records if item.action_id == action_id]
        penalties = {
            "risk_underestimated": 0.30,
            "unmodeled_transition": 0.24,
            "state_mismatch": 0.20,
            "resource_cost": 0.16,
            "observation_incomplete": 0.12,
            "outcome_bias": 0.08,
        }
        count = len(history)
        shrinkage = count / (count + 3.0)
        empirical_penalty = (
            sum(penalties.get(item.error_reason, 0.0) for item in history) / count
            if count else 0.0
        )
        forecast_penalty = min(0.35, max(0.0, shrinkage * empirical_penalty))
        preference, comparisons = self.pairwise_preference(action_id)
        drift = self.strategy_drift(action_id)
        pairwise_penalty = 0.20 * (1.0 - preference) if comparisons >= 2 else 0.0
        drift_penalty = 0.15 if drift.detected else 0.0
        return min(0.65, forecast_penalty + pairwise_penalty + drift_penalty)



    def choose_exploration_action(
        self, current_action: str, *, candidate_values: Mapping[str, float],
        uncertainty: Mapping[str, float], risk_costs: Mapping[str, float],
        verified_counts: Mapping[str, int], exploration_weight: float = 0.20,
        max_risk_cost: float = 0.25, minimum_evidence: int = 2,
    ) -> ExplorationDecision:
        """Rank safe alternatives using bounded uncertainty bonuses and verified evidence."""
        if not isinstance(current_action, str) or not current_action.strip():
            raise ValueError("current_action must be non-empty")
        if not isinstance(candidate_values, Mapping) or current_action not in candidate_values or not candidate_values:
            raise ValueError("candidate_values must include the current action")
        if set(uncertainty) != set(candidate_values) or set(risk_costs) != set(candidate_values) or set(verified_counts) != set(candidate_values):
            raise ValueError("candidate statistics must cover identical actions")
        for name, value in (("exploration_weight", exploration_weight), ("max_risk_cost", max_risk_cost)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be finite and in [0, 1]")
        if isinstance(minimum_evidence, bool) or not isinstance(minimum_evidence, int) or minimum_evidence < 1:
            raise ValueError("minimum_evidence must be positive")
        scores: dict[str, float] = {}
        for action in candidate_values:
            value, bonus, risk, count = candidate_values[action], uncertainty[action], risk_costs[action], verified_counts[action]
            if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)) for x in (value, bonus, risk)):
                raise ValueError("candidate statistics must be finite numbers")
            if not -1 <= value <= 1 or not 0 <= bonus <= 1 or not 0 <= risk <= 1:
                raise ValueError("value must be [-1,1], uncertainty and risk must be [0,1]")
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ValueError("verified counts must be non-negative integers")
            if risk <= max_risk_cost:
                scores[action] = float(value) + exploration_weight * float(bonus) / math.sqrt(max(1, count)) - float(risk)
        if current_action not in scores:
            raise ValueError("current strategy exceeds the configured exploration risk limit")
        selected = max(scores, key=lambda action: (scores[action], action))
        explored = selected != current_action and verified_counts[selected] >= minimum_evidence
        if selected != current_action and not explored:
            selected = current_action
        return ExplorationDecision(
            selected_action=selected, current_action=current_action, scores=scores,
            risk_costs={action: float(risk_costs[action]) for action in scores},
            explored_alternative=explored,
            reason="bounded_evidence_supported_exploration" if explored else "retain_current_strategy_until_safe_evidence",
        )

    def begin_strategy_switch(
        self, switch_id: str, *, previous_action: str, selected_action: str,
        baseline_value: float, verified_evidence_count: int,
    ) -> str:
        """Stage a strategy change; the caller applies it only after this durable record."""
        if not isinstance(switch_id, str) or not switch_id.strip() or switch_id in self._switches:
            raise ValueError("switch_id must be unique and non-empty")
        if not all(isinstance(x, str) and x.strip() for x in (previous_action, selected_action)) or previous_action == selected_action:
            raise ValueError("a switch requires two distinct non-empty actions")
        if isinstance(baseline_value, bool) or not isinstance(baseline_value, (int, float)) or not math.isfinite(float(baseline_value)) or not -1 <= float(baseline_value) <= 1:
            raise ValueError("baseline_value must be finite and in [-1, 1]")
        if isinstance(verified_evidence_count, bool) or not isinstance(verified_evidence_count, int) or verified_evidence_count < 1:
            raise ValueError("verified_evidence_count must be positive")
        record = {"switch_id": switch_id, "previous_action": previous_action,
                  "selected_action": selected_action, "baseline_value": float(baseline_value),
                  "verified_evidence_count": verified_evidence_count, "status": "pending"}
        self._switches[switch_id] = record
        self._active_actions[switch_id] = selected_action
        self._persist()
        return selected_action

    def observe_strategy_switch(
        self, switch_id: str, *, observed_value: float, verified: bool,
        provenance: str, rollback_tolerance: float = 0.05,
    ) -> StrategySwitchResult:
        """Confirm a switch or roll back to its prior action from verified outcome evidence."""
        record = self._switches.get(switch_id)
        if record is None:
            raise KeyError(f"unknown switch_id: {switch_id}")
        if record["status"] != "pending":
            raise ValueError("strategy switch has already been resolved")
        if verified is not True or not isinstance(provenance, str) or not provenance.strip():
            raise PermissionError("switch evaluation requires verified feedback and provenance")
        if isinstance(observed_value, bool) or not isinstance(observed_value, (int, float)) or not math.isfinite(float(observed_value)) or not -1 <= float(observed_value) <= 1:
            raise ValueError("observed_value must be finite and in [-1, 1]")
        if isinstance(rollback_tolerance, bool) or not isinstance(rollback_tolerance, (int, float)) or not math.isfinite(float(rollback_tolerance)) or not 0 <= float(rollback_tolerance) <= 2:
            raise ValueError("rollback_tolerance must be finite and in [0, 2]")
        baseline = float(record["baseline_value"])
        rollback = float(observed_value) < baseline - float(rollback_tolerance)
        active = record["previous_action"] if rollback else record["selected_action"]
        updated = {**record, "status": "rolled_back" if rollback else "confirmed",
                   "observed_value": float(observed_value), "provenance": provenance,
                   "active_action": active}
        self._switches[switch_id] = updated
        self._active_actions[switch_id] = active
        self._persist()
        return StrategySwitchResult(
            switch_id, record["previous_action"], record["selected_action"],
            float(observed_value), baseline, rollback, active,
            "verified_outcome_below_baseline_rollback" if rollback else "verified_outcome_meets_baseline_confirm",
        )

    def active_strategy(self, switch_id: str) -> str | None:
        """Return the persisted selected or rolled-back action for a switch."""
        return self._active_actions.get(switch_id)

    def diagnose(self, action_id: str, *, minimum_samples: int = 3) -> ForecastDiagnosis | None:
        """Explain the dominant forecast error and quantify a conservative correction."""
        if not isinstance(action_id, str) or not action_id.strip():
            raise ValueError("action_id must be a non-empty string")
        if isinstance(minimum_samples, bool) or not isinstance(minimum_samples, int) or minimum_samples < 1:
            raise ValueError("minimum_samples must be a positive integer")
        history = [item for item in self._records if item.action_id == action_id]
        if len(history) < minimum_samples:
            return None
        count = len(history)
        predicted = sum(item.predicted_utility for item in history) / count
        observed = sum(item.observed_value for item in history) / count
        bias = predicted - observed
        mae = sum(item.absolute_error for item in history) / count
        confidence = sum(item.confidence for item in history) / count
        # Compare average confidence with empirical accuracy derived from absolute error.
        empirical_reliability = max(0.0, min(1.0, 1.0 - mae / 2.0))
        confidence_gap = confidence - empirical_reliability
        if abs(bias) <= 0.05 and abs(confidence_gap) <= 0.05:
            calibration = "well_calibrated"
        elif bias > 0.05 and confidence_gap > 0.05:
            calibration = "overestimated_and_overconfident"
        elif bias > 0.05:
            calibration = "utility_overestimated"
        elif bias < -0.05 and confidence_gap <= -0.05 + 1e-12:
            # Include the exact threshold despite binary floating-point
            # representation (for example, 0.2 - (1 - 1.5 / 2)).
            calibration = "underestimated_and_underconfident"
        elif bias < -0.05:
            calibration = "utility_underestimated"
        elif confidence_gap > 0.05:
            calibration = "overconfident"
        else:
            calibration = "underconfident"
        shrinkage = count / (count + 3.0)
        reason_counts: dict[str, int] = {}
        for item in history:
            reason_counts[item.error_reason] = reason_counts.get(item.error_reason, 0) + 1
        dominant_reason = min(reason_counts, key=lambda reason: (-reason_counts[reason], reason))
        return ForecastDiagnosis(
            action_id=action_id, sample_count=count,
            mean_predicted_utility=predicted, mean_observed_value=observed,
            mean_bias=bias, mean_absolute_error=mae,
            mean_confidence=confidence, calibration=calibration,
            recommended_utility_shift=-shrinkage * bias,
            confidence_penalty=max(0.0, confidence_gap) * shrinkage,
            dominant_error_reason=dominant_reason,
            recommended_strategy_adjustment=self.STRATEGY_ADJUSTMENTS[dominant_reason],
        )

    def history(self, action_id: str | None = None) -> tuple[ForecastRecord, ...]:
        records = self._records if action_id is None else [x for x in self._records if x.action_id == action_id]
        return tuple(records)
