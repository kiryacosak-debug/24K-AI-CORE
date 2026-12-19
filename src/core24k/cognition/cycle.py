"""Integrated evidence-to-decision-to-feedback cognitive cycle."""
from __future__ import annotations

from dataclasses import dataclass
import json
from datetime import datetime
from typing import Iterable, Mapping, Any

from core24k.cognition.beliefs import BeliefLedger, Proposition
from core24k.cognition.decision import DecisionCandidate, DecisionEngine, DecisionResult
from core24k.cognition.plan_feedback import PlanExecutionObserver, PlanObservation
from core24k.cognition.planning import EvidenceGroundedPlanner, GroundedPlan
from core24k.cognition.projection import proposition_fact
from core24k.cognition.revision import ReasoningErrorKind, ReasoningRevisionLedger, RevisionProposal
from core24k.cognition.symbolic import ActionOperator, PlanResult, WorldState
from core24k.learning.feedback import (
    LearningLedger, Prediction, PredictionOutcome, persist_verified_feedback_example,
)
from core24k.learning.hypothesis import HypothesisEvaluation, HypothesisEvaluator
from core24k.learning.induction import (
    ConceptInductionEngine, InductionObservation, RelationProposal,
    observations_from_episodes,
)
from core24k.learning.planner_guidance import LearningGuidedPlanner
from core24k.learning.forecast_calibration import ActionForecastCalibrator


@dataclass(frozen=True)
class NativeExperimentSelection:
    """Evidence-backed next-step decision; selection never executes or activates."""
    recommendation: Any
    allowed: bool
    reason: str
    learning_guidance_action: str | None
    requires_human_approval: bool = True


@dataclass(frozen=True)
class ReplannedExecution:
    """A fresh plan grounded in a verified observed state, not the stale initial state."""
    source_prediction_id: str
    observed_state: WorldState
    previous_actions: tuple[str, ...]
    result: PlanResult
    context_ref: str | None


class CognitiveCycle:
    """One explicit loop from sourced knowledge to audited revision proposal."""

    def __init__(
        self, *, beliefs: BeliefLedger | None = None, memory: Any | None = None,
        learning_ledger: LearningLedger | None = None,
        min_verified_action_examples: int = 3,
        induction_engine: ConceptInductionEngine | None = None,
        hypothesis_evaluator: HypothesisEvaluator | None = None,
        decision_engine: DecisionEngine | None = None,
        planner: EvidenceGroundedPlanner | None = None,
        observer: PlanExecutionObserver | None = None,
        revisions: ReasoningRevisionLedger | None = None,
        associative_memory: Any | None = None,
        causal_memory: Any | None = None,
        causal_learning_engine: Any | None = None,
        knowledge_engine: Any | None = None,
        forecast_store: Any | None = None,
        forecast_context: Any | None = None,
    ) -> None:
        if memory is not None and not isinstance(getattr(memory, "beliefs", None), BeliefLedger):
            raise TypeError("memory must expose a BeliefLedger as .beliefs")
        if beliefs is not None and memory is not None and beliefs is not memory.beliefs:
            raise ValueError("explicit beliefs must be the same ledger owned by memory")
        if observer is not None and learning_ledger is not None and observer.ledger is not learning_ledger:
            raise ValueError("observer and cycle must share the same LearningLedger")
        self.memory = memory
        self.associative_memory = associative_memory
        self.causal_memory = causal_memory
        if causal_learning_engine is None:
            from core24k.training.causal_learning import CausalLearningEngine
            causal_learning_engine = CausalLearningEngine()
        self.causal_learning_engine = causal_learning_engine
        if knowledge_engine is None:
            from core24k.training.knowledge_integration import KnowledgeIntegrationEngine
            knowledge_engine = KnowledgeIntegrationEngine()
        self.knowledge_engine = knowledge_engine
        self.beliefs = (
            memory.beliefs if memory is not None
            else beliefs if beliefs is not None
            else BeliefLedger()
        )
        self.learning_ledger = (
            observer.ledger if observer is not None
            else learning_ledger if learning_ledger is not None
            else LearningLedger()
        )
        self.decision_engine = decision_engine if decision_engine is not None else DecisionEngine()
        self.planner = planner if planner is not None else EvidenceGroundedPlanner()
        self.observer = observer if observer is not None else PlanExecutionObserver(self.learning_ledger)
        self.forecast_calibrator = ActionForecastCalibrator(store=forecast_store, context=forecast_context)
        self.learning_planner = LearningGuidedPlanner(
            self.learning_ledger, self.planner.planner,
            min_verified_examples=min_verified_action_examples,
        )
        self.induction_engine = induction_engine if induction_engine is not None else ConceptInductionEngine()
        self.hypothesis_evaluator = hypothesis_evaluator if hypothesis_evaluator is not None else HypothesisEvaluator()
        self.revisions = revisions if revisions is not None else ReasoningRevisionLedger()

    @classmethod
    def from_persistent_feedback(cls, store, context, **kwargs):
        """Restore durable feedback history before constructing the decision planner."""
        if "learning_ledger" in kwargs:
            raise ValueError("learning_ledger is loaded from the persistent feedback store")
        if not callable(getattr(store, "load", None)):
            raise TypeError("feedback store must provide load(context=...)")
        return cls(learning_ledger=store.load(context=context), **kwargs)

    def assess_learning_history(
        self, ledger: Any, *, context: Any, model_id: str,
        benchmark_sha256: str,
    ):
        """Use durable same-tenant learning history to guide the next cycle."""
        from core24k.training.learning_history import recommend_learning_action
        if not callable(getattr(ledger, "list", None)):
            raise TypeError("ledger must provide list(context=..., model_id=...)")
        records = ledger.list(context=context, model_id=model_id)
        return recommend_learning_action(records, benchmark_sha256=benchmark_sha256)

    def consolidate_memory(self, candidate: Any, *, context: Any, now: datetime | None = None):
        if self.associative_memory is None:
            raise RuntimeError("durable associative memory is not configured")
        return self.associative_memory.consolidate(candidate, context=context, now=now)

    def retrieve_memory(self, query: Any, *, context: Any, limit: int = 8):
        if self.associative_memory is None:
            raise RuntimeError("durable associative memory is not configured")
        return self.associative_memory.retrieve(query, context=context, limit=limit)

    def accept_experience(self, *, model: Any, context: Any, **experience: Any):
        if self.associative_memory is None:
            raise RuntimeError("durable associative memory is not configured")
        return self.associative_memory.accept_experience(model=model, context=context, **experience)

    def memory_model_inputs_for_context(self, *, model: Any, context: Any, input_ids: Any,
                                        attention_mask: Any = None, visual_inputs: Any = None,
                                        images: Any = None, video_clips: Any = None,
                                        audio_waveforms: Any = None, limit: int = 8):
        if self.associative_memory is None:
            raise RuntimeError("durable associative memory is not configured")
        keys, _ = model.encode_memory_experience(
            input_ids, attention_mask, visual_inputs, images=images,
            video_clips=video_clips, audio_waveforms=audio_waveforms,
        )
        if keys.shape[0] != 1:
            raise ValueError("memory retrieval currently requires exactly one context")
        return self.associative_memory.model_inputs(keys[0], context=context, limit=limit)

    def reason_with_persistent_memory(
        self, *, model: Any, context: Any, input_ids: Any,
        attention_mask: Any = None, visual_inputs: Any = None,
        images: Any = None, video_clips: Any = None, limit: int = 8,
    ):
        """Run one native reasoning pass conditioned on retrieved durable experience.

        The current text/image/video context creates the retrieval query. Retrieved
        tenant-scoped memories are then supplied to the same model forward pass;
        an empty memory store safely falls back to native context-only reasoning.
        """
        if self.associative_memory is None:
            raise RuntimeError("durable associative memory is not configured")
        if not callable(model):
            raise TypeError("model must be callable")
        if getattr(model, "width", None) is None:
            raise TypeError("model must expose its native width")
        if getattr(input_ids, "ndim", None) != 2 or input_ids.shape[0] != 1:
            raise ValueError("persistent-memory reasoning currently requires one context")
        memory_inputs = self.memory_model_inputs_for_context(
            model=model, context=context, input_ids=input_ids,
            attention_mask=attention_mask, visual_inputs=visual_inputs,
            images=images, video_clips=video_clips, limit=limit,
        )
        if memory_inputs is not None:
            memory_inputs = {
                name: tensor.to(device=input_ids.device)
                for name, tensor in memory_inputs.items()
            }
        return model(
            input_ids, attention_mask=attention_mask, visual_inputs=visual_inputs,
            images=images, video_clips=video_clips,
            **(memory_inputs or {}),
        )

    def memory_model_inputs(self, query: Any, *, context: Any, limit: int = 8):
        if self.associative_memory is None:
            raise RuntimeError("durable associative memory is not configured")
        return self.associative_memory.model_inputs(query, context=context, limit=limit)

    def learn_from_corpus(self, model: Any, corpus: Any, *, ontology: Any, device: Any,
                          config: Any = None, promotion_policy: Any = None,
                          training_example_ids: frozenset[str] | None = None,
                          replay_action_priority: Any = None,
                          replay_example_priority: Any = None,
                          visual_records: Any = None, visual_input_dims: Any = None,
                          video_records: Any = None, tokenizer: Any = None,
                          semantic_memory: Any = None, semantic_context_ref: str | None = None):
        from core24k.training.controlled_learning import (
            ControlledLearningConfig, learn_and_promote,
        )
        from core24k.training.promotion import PromotionPolicy
        if config is None:
            config = ControlledLearningConfig()
        if promotion_policy is None:
            promotion_policy = PromotionPolicy()
        return learn_and_promote(
            model, corpus, ontology=ontology, device=device,
            config=config, promotion_policy=promotion_policy,
            training_example_ids=training_example_ids,
            replay_action_priority=replay_action_priority,
            replay_example_priority=replay_example_priority,
            visual_records=visual_records, visual_input_dims=visual_input_dims,
            video_records=video_records, tokenizer=tokenizer,
            semantic_memory=semantic_memory, semantic_context_ref=semantic_context_ref,
        )

    def ingest_verified_training_feedback(self, corpus: Any, *, prediction_id: str, example: Any):
        """Add explicitly labeled feedback only after ledger verification."""
        from core24k.training.feedback_ingestion import ingest_verified_feedback
        return ingest_verified_feedback(
            self.learning_ledger, corpus,
            prediction_id=prediction_id, example=example,
        )

    def ingest_verified_plan_feedback(self, observation: PlanObservation, corpus: Any, example: Any):
        """Bridge a canonical observed plan result into rights-checked training data.

        The action/value labels and training text remain caller-supplied; this
        method only admits them after the observer reconciles the exact trace
        with its recorded plan and the shared ledger verifies its provenance.
        """
        from core24k.data.cognitive_experiences import (
            CognitiveExperienceCorpus, CognitiveTrainingExample,
        )
        from core24k.training.feedback_ingestion import ingest_verified_feedback

        if not isinstance(corpus, CognitiveExperienceCorpus):
            raise TypeError("corpus must be a CognitiveExperienceCorpus")
        if not isinstance(example, CognitiveTrainingExample):
            raise TypeError("example must be a CognitiveTrainingExample")
        assessment = self.observer.validate_observation(observation)
        if assessment.prediction.prediction_id != observation.prediction_id:
            raise PermissionError("observation does not resolve to its canonical prediction")
        if assessment.outcome is None or assessment.outcome.outcome_id != observation.outcome_id:
            raise PermissionError("observation does not resolve to its canonical outcome")
        return ingest_verified_feedback(
            self.learning_ledger, corpus,
            prediction_id=observation.prediction_id, example=example,
        )

    def analyze_causal_history(
        self, *, context: Any, model_id: str, benchmark_sha256: str,
    ):
        """Analyze tenant-scoped intervention history for one model and benchmark."""
        if self.causal_memory is None:
            raise RuntimeError("causal intervention memory is not configured")
        records = self.causal_memory.for_benchmark(
            context=context, model_id=model_id, benchmark_sha256=benchmark_sha256,
        )
        return self.causal_learning_engine.analyze(records)

    def integrate_causal_knowledge(self, *, context: Any, model_id: str, benchmark_sha256: str):
        """Distill repeated causal findings into tenant-scoped reusable knowledge."""
        report = self.analyze_causal_history(context=context, model_id=model_id, benchmark_sha256=benchmark_sha256)
        tenant_id = getattr(getattr(context, "tenant", None), "tenant_id", None)
        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValueError("authenticated context must expose tenant.tenant_id")
        return self.knowledge_engine.integrate(report, tenant_id=tenant_id, model_id=model_id)

    def retrieve_causal_knowledge(self, *, context: Any, model_id: str,
                                  benchmark_sha256: str | None = None,
                                  protocol_sha256: str | None = None,
                                  parameter: str | None = None):
        """Retrieve reusable findings within the caller's tenant and model boundary."""
        tenant_id = getattr(getattr(context, "tenant", None), "tenant_id", None)
        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValueError("authenticated context must expose tenant.tenant_id")
        if benchmark_sha256 is None:
            raise ValueError("benchmark_sha256 is required to keep causal knowledge evidence-scoped")
        records = self.causal_memory.for_benchmark(
            context=context, model_id=model_id, benchmark_sha256=benchmark_sha256,
        )
        report = self.causal_learning_engine.analyze(records)
        derived = self.knowledge_engine.integrate(
            report, tenant_id=tenant_id, model_id=model_id,
        ).integrated
        return tuple(item for item in derived
            if (protocol_sha256 is None or item.protocol_sha256 == protocol_sha256)
            and (parameter is None or item.parameter == parameter))

    def recommend_causal_experiment(
        self, *, context: Any, model_id: str, benchmark_sha256: str,
        current_parameters: Mapping[str, Any], minimum_samples: int = 3,
    ):
        """Propose one evidence-backed parameter change; never applies it."""
        from core24k.training.causal_learning import recommend_single_variable_change
        report = self.analyze_causal_history(
            context=context, model_id=model_id, benchmark_sha256=benchmark_sha256,
        )
        return recommend_single_variable_change(
            current_parameters, report, minimum_samples=minimum_samples,
        )


    def select_next_native_experiment(
        self, *, context: Any, model_id: str, benchmark_sha256: str,
        current_parameters: Mapping[str, Any],
        learning_guidance: Any | None = None,
        minimum_samples: int = 3,
    ) -> NativeExperimentSelection:
        """Combine persistent cycle guidance with matched causal evidence.

        Regressions and already-registered candidates take priority over another
        experiment. Only a repeated, benchmark-matched causal recommendation can
        pass this selector. It never trains, promotes, or activates a candidate.
        """
        recommendation = self.recommend_causal_experiment(
            context=context, model_id=model_id,
            benchmark_sha256=benchmark_sha256,
            current_parameters=current_parameters,
            minimum_samples=minimum_samples,
        )
        action = (
            getattr(learning_guidance, "action", None)
            if learning_guidance is not None else None
        )
        blocked = {
            "retain_active_and_investigate":
                "The latest learning cycle was rejected; investigate it before another experiment.",
            "pause_and_review_regressions":
                "Regressions outnumber improvements on this benchmark; pause new experiments.",
            "submit_registered_candidate_for_review":
                "A registered candidate already awaits review; evaluate it before creating another.",
        }
        if action in blocked:
            return NativeExperimentSelection(
                recommendation, False, blocked[action], action, True,
            )
        if action is not None and action not in {
            "collect_more_evidence", "retain_active_and_collect_evidence",
        }:
            return NativeExperimentSelection(
                recommendation, False,
                "Unknown learning guidance; fail closed and retain the active model.",
                action, True,
            )
        if recommendation.proposed_parameters is None:
            return NativeExperimentSelection(
                recommendation, False, recommendation.recommendation, action, True,
            )
        return NativeExperimentSelection(
            recommendation, True,
            "Repeated matched causal evidence supports one isolated candidate experiment. "
            "Explicit human approval and held-out evaluation remain mandatory.",
            action, True,
        )

    def execute_recommended_native_experiment(
        self, *, context: Any, model_id: str, cycle_id: str,
        active_model: Any, corpus: Any, ontology: Any, device: Any,
        current_config: Any, approved: bool, minimum_samples: int = 3,
        promotion_policy: Any = None, learning_guidance: Any | None = None,
    ):
        """Close the causal-learning loop through isolated native training.

        Returns (recommendation, execution). No candidate is trained unless the
        evidence supports one change and the caller explicitly approves it.
        A successful held-out gate is recorded, but never activates the model.
        """
        if self.causal_memory is None:
            raise RuntimeError("causal intervention memory is not configured")
        from dataclasses import asdict
        from core24k.training.controlled_learning import ControlledLearningConfig
        from core24k.training.causal_memory import ControlledExperimentProposal
        from core24k.training.experiment_execution import execute_native_controlled_experiment
        from core24k.training.learning_history import examples_fingerprint
        from core24k.training.promotion import PromotionPolicy

        if not isinstance(current_config, ControlledLearningConfig):
            raise TypeError("current_config must be a ControlledLearningConfig")
        if type(approved) is not bool:
            raise TypeError("approved must be a boolean")
        policy = promotion_policy if promotion_policy is not None else PromotionPolicy()
        benchmark_sha256 = examples_fingerprint(
            corpus.split(seed=current_config.split_seed)["test"]
        )
        selection = self.select_next_native_experiment(
            context=context, model_id=model_id,
            benchmark_sha256=benchmark_sha256,
            current_parameters=asdict(current_config),
            learning_guidance=learning_guidance,
            minimum_samples=minimum_samples,
        )
        recommendation = selection.recommendation
        if not selection.allowed:
            return recommendation, None

        evidence = recommendation.evidence
        proposal = ControlledExperimentProposal(
            proposed_parameters=recommendation.proposed_parameters,
            changed_parameter=recommendation.changed_parameter,
            matching_cycles=evidence.samples,
            improved=0,
            regressed=0,
            mean_action_accuracy_delta=evidence.mean_action_accuracy_delta,
            requires_human_approval=True,
            recommendation=recommendation.recommendation,
        )
        execution = execute_native_controlled_experiment(
            context=context, model_id=model_id, cycle_id=cycle_id,
            active_model=active_model, corpus=corpus, ontology=ontology,
            device=device, current_config=current_config, proposal=proposal,
            causal_memory=self.causal_memory, approved=approved,
            promotion_policy=policy,
        )
        return recommendation, execution

    def record_grounded_plan(self, *, plan_id: str, strategy_id: str,
                             plan: GroundedPlan, created_at: datetime,
                             context_ref: str | None = None):
        """Register a reached plan as a prediction before external execution."""
        return self.observer.record_plan(
            plan_id, strategy_id, plan, created_at=created_at,
            context_ref=context_ref,
        )

    def observe_plan_execution(self, plan_id: str, *, outcome_id: str,
                               observed_actions: tuple[str, ...],
                               final_state: WorldState, observed_at: datetime,
                               source: str, verified: bool = False,
                               provenance: str | None = None,
                               observed_value: float | None = None,
                               error_reason: str = "unspecified",
                               feedback_store=None, context=None):
        """Feed an externally observed execution trace back into the shared ledger."""
        if error_reason not in self.forecast_calibrator.ERROR_REASONS:
            raise ValueError(f"error_reason must be one of {sorted(self.forecast_calibrator.ERROR_REASONS)}")
        observation = self.observer.observe(
            plan_id, outcome_id=outcome_id, observed_actions=observed_actions,
            final_state=final_state, observed_at=observed_at, source=source,
            verified=verified, provenance=provenance, observed_value=observed_value,
            error_reason=error_reason,
            feedback_store=feedback_store, context=context,
        )
        if verified and provenance:
            assessment = self.observer.validate_observation(observation)
            if assessment.status.value in {"match", "mismatch"}:
                context_ref = assessment.prediction.context_ref
                observed_set = set(observed_actions)
                for action_id in dict.fromkeys(observation.expected_actions):
                    succeeded = (
                        observation.goal_achieved
                        and observation.action_sequence_match
                        and action_id in observed_set
                    )
                    prediction_id = f"{plan_id}:action:{action_id}"
                    action_prediction = Prediction(
                        prediction_id=prediction_id,
                        strategy_id=action_id,
                        expected_outcome=json.dumps(
                            {"action_id": action_id, "succeeded": True},
                            sort_keys=True, separators=(",", ":"),
                        ),
                        created_at=observed_at,
                        context_ref=context_ref,
                    )
                    action_outcome = PredictionOutcome(
                        outcome_id=f"{outcome_id}:action:{action_id}",
                        prediction_id=prediction_id,
                        observed_outcome=json.dumps(
                            {"action_id": action_id, "succeeded": succeeded},
                            sort_keys=True, separators=(",", ":"),
                        ),
                        observed_at=observed_at,
                        source=source,
                        verified=True,
                        provenance=provenance,
                        observed_value=(
                            observed_value if observed_value is not None
                            else 1.0 if succeeded else -1.0
                        ),
                    )
                    if feedback_store is not None:
                        append_atomic = getattr(feedback_store, "append_feedback", None)
                        if callable(append_atomic):
                            # Persist the pair in one transaction. A crash or
                            # constraint failure cannot leave an orphan prediction.
                            append_atomic(
                                action_prediction, action_outcome, context=context,
                            )
                        else:
                            # Compatibility for older external adapters.
                            feedback_store.append_prediction(
                                action_prediction, context=context,
                            )
                            feedback_store.append_outcome(
                                action_outcome, context=context,
                            )
                    # Update the in-memory planner only after durable persistence.
                    self.learning_ledger.record_prediction(action_prediction)
                    self.learning_ledger.record_outcome(action_outcome)
        durable_reconciliation = callable(
            getattr(feedback_store, "append_plan_observation", None)
        )
        if (not durable_reconciliation and verified and provenance
                and observed_value is not None
                and self.forecast_calibrator.has_pending(plan_id)):
            self.forecast_calibrator.observe(
                plan_id, observed_actions=observed_actions, observed_value=observed_value,
                verified=True, provenance=provenance, error_reason=error_reason,
            )
        return observation

    def replan_after_observation(
        self, observation: PlanObservation, *,
        known_goals: Iterable[Proposition],
        actions: Iterable[ActionOperator],
    ) -> ReplannedExecution:
        """Replan from a verified execution state using newly accumulated action evidence.

        Unverified traces cannot alter the planner's state. The original prediction
        is reconciled first; the new search starts at the externally observed state,
        not at the obsolete pre-execution belief projection.
        """
        assessment = self.observer.validate_observation(observation)
        if assessment.outcome is None or not assessment.outcome.verified or not assessment.outcome.provenance:
            raise PermissionError("replanning requires a verified observed state with provenance")
        goals = tuple(dict.fromkeys(known_goals))
        if not goals or not all(isinstance(item, Proposition) for item in goals):
            raise ValueError("known_goals must contain at least one Proposition")
        operators = tuple(actions)
        priorities, _ = self.learning_planner.fuse_action_priorities(
            operators, context_ref=assessment.prediction.context_ref,
        )
        risks = self.learning_planner.action_risk_costs(
            operators, context_ref=assessment.prediction.context_ref,
        )
        result = self.planner.planner.plan(
            observation.final_state,
            (proposition_fact(item) for item in goals),
            operators,
            action_priorities=priorities,
            action_risk_costs=risks,
        )
        return ReplannedExecution(
            observation.prediction_id, observation.final_state,
            observation.observed_actions, result,
            assessment.prediction.context_ref,
        )

    def propose_revision_from_observation(
        self, observation: PlanObservation, *, proposal_id: str,
        error_kind: ReasoningErrorKind, diagnosis: str,
        revised_conclusion: str, created_at: datetime,
        supporting_evidence_ids: tuple[str, ...] = (),
        contradicting_evidence_ids: tuple[str, ...] = (),
    ) -> RevisionProposal:
        """Turn a validated mismatch into an auditable proposal, never an auto-edit."""
        assessment = self.observer.validate_observation(observation)
        if assessment.status.value != "mismatch":
            raise ValueError("reasoning revision requires an observed mismatch")
        return self.observer.propose_revision(
            observation.prediction_id, self.revisions,
            proposal_id=proposal_id, error_kind=error_kind,
            diagnosis=diagnosis, revised_conclusion=revised_conclusion,
            created_at=created_at,
            supporting_evidence_ids=supporting_evidence_ids,
            contradicting_evidence_ids=contradicting_evidence_ids,
        )

    def decide_revision(self, proposal_id: str, *, decision_id: str,
                        accept: bool, rationale: str, decided_at: datetime):
        """Record explicit acceptance/rejection; accepted proposals remain proposals."""
        return self.revisions.decide(
            proposal_id, decision_id=decision_id, accept=accept,
            rationale=rationale, decided_at=decided_at,
        )

    def decide(self, candidates: Iterable[DecisionCandidate]) -> DecisionResult:
        return self.decision_engine.decide(candidates, beliefs=self.beliefs)

    def plan(self, *, known_propositions: Iterable[Proposition], goals: Iterable[Proposition],
             actions: Iterable[ActionOperator], action_priorities: Mapping[str, float] | None = None,
             context_ref: str | None = None) -> GroundedPlan:
        operators = tuple(actions)
        priorities, _ = self.learning_planner.fuse_action_priorities(
            operators, action_priorities, context_ref=context_ref,
        )
        risk_costs = self.learning_planner.action_risk_costs(
            operators, context_ref=context_ref,
        )
        return self.planner.plan(
            self.beliefs, known_propositions=known_propositions, goals=goals,
            actions=operators, action_priorities=priorities,
            action_risk_costs=risk_costs,
        )

    def compare_plans(
        self, *, known_propositions: Iterable[Proposition],
        goals: Iterable[Proposition], actions: Iterable[ActionOperator],
        max_plans: int = 3,
        action_priorities: Mapping[str, float] | None = None,
        context_ref: str | None = None,
        action_forecast_costs: Mapping[str, float] | None = None,
        additional_action_risk_costs: Mapping[str, float] | None = None,
    ) -> tuple[GroundedPlan, ...]:
        """Compare routes using learned preferences, verified risk and supplied evidence."""
        operators = tuple(actions)
        priorities, _ = self.learning_planner.fuse_action_priorities(
            operators, action_priorities, context_ref=context_ref,
        )
        risks = self.learning_planner.action_risk_costs(
            operators, context_ref=context_ref,
        )
        if additional_action_risk_costs is not None:
            if not isinstance(additional_action_risk_costs, Mapping):
                raise TypeError("additional_action_risk_costs must be a mapping")
            action_ids = {item.action_id for item in operators}
            if set(additional_action_risk_costs) - action_ids:
                raise ValueError("additional risk costs contain unknown actions")
            for action_id, raw_cost in additional_action_risk_costs.items():
                if isinstance(raw_cost, bool) or not isinstance(raw_cost, (int, float)):
                    raise ValueError("additional risk costs must be finite and non-negative")
                cost = float(raw_cost)
                if not (cost >= 0.0 and cost < float("inf")):
                    raise ValueError("additional risk costs must be finite and non-negative")
                risks[action_id] = min(1.0, risks.get(action_id, 0.0) + cost)
        return self.planner.plan_alternatives(
            self.beliefs, known_propositions=known_propositions,
            goals=goals, actions=operators, max_plans=max_plans,
            action_priorities=priorities, action_risk_costs=risks,
            action_forecast_costs=action_forecast_costs,
        )

    def compare_plans_with_persistent_interventions(
        self, *, experience_store: Any, store_context: Any,
        known_propositions: Iterable[Proposition], goals: Iterable[Proposition],
        actions: Iterable[ActionOperator], max_plans: int = 3,
        context_ref: str | None = None, min_verified_examples: int = 2,
        action_priorities: Mapping[str, float] | None = None,
    ) -> tuple[GroundedPlan, ...]:
        """Use tenant-scoped, rights-verified intervention outcomes to guide routes."""
        if not callable(getattr(experience_store, "load", None)):
            raise TypeError("experience_store must provide load(context=...)")
        if isinstance(min_verified_examples, bool) or not isinstance(min_verified_examples, int) or min_verified_examples < 1:
            raise ValueError("min_verified_examples must be a positive integer")
        corpus = experience_store.load(context=store_context)
        examples = tuple(corpus.examples())
        operators = tuple(actions)
        action_ids = {item.action_id for item in operators}
        rewards: dict[str, list[float]] = {action_id: [] for action_id in action_ids}
        for example in examples:
            if getattr(example, "rights_verified", False) is not True:
                continue
            if not isinstance(getattr(example, "license_id", None), str) or not example.license_id.strip():
                continue
            observations = getattr(example, "counterfactual_action_values", None)
            if observations is None:
                continue
            if not isinstance(observations, Mapping):
                raise ValueError("stored counterfactual action values must be a mapping")
            for action_id, value in observations.items():
                if action_id not in action_ids:
                    continue
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError("stored intervention values must be finite numbers")
                score = float(value)
                if not (-1.0 <= score <= 1.0 and score == score and abs(score) < float("inf")):
                    raise ValueError("stored intervention values must be finite and in [-1, 1]")
                rewards[action_id].append(score)
        intervention_priorities: dict[str, float] = {}
        intervention_risks: dict[str, float] = {}
        for action_id, values in rewards.items():
            count = len(values)
            if count < min_verified_examples:
                continue
            mean = sum(values) / count
            variance = sum((value - mean) ** 2 for value in values) / count
            dispersion = variance ** 0.5
            evidence_strength = count / (count + min_verified_examples)
            normalized_reward = (mean + 1.0) / 2.0
            intervention_priorities[action_id] = (
                0.5 + evidence_strength * (normalized_reward - 0.5)
            )
            intervention_risks[action_id] = evidence_strength * min(1.0, dispersion / 2.0)
        return self.compare_plans(
            known_propositions=known_propositions, goals=goals,
            actions=operators, max_plans=max_plans, context_ref=context_ref,
            action_priorities=(
                dict(action_priorities or {}) | intervention_priorities
            ),
            additional_action_risk_costs=intervention_risks,
        )

    def compare_plans_with_model_forecasts(
        self, *, model_output: Any, action_indices: Mapping[str, int],
        known_propositions: Iterable[Proposition], goals: Iterable[Proposition],
        actions: Iterable[ActionOperator], max_plans: int = 3,
        context_ref: str | None = None,
        forecast_id: str | None = None,
        action_priorities: Mapping[str, float] | None = None,
        experience_store: Any | None = None,
        store_context: Any | None = None,
        min_intervention_examples: int = 2,
    ) -> tuple[GroundedPlan, ...]:
        """Rank routes using native forecasts and optional durable intervention evidence."""
        utilities = getattr(model_output, "predicted_action_utilities", None)
        confidences = getattr(model_output, "predicted_action_confidences", None)
        if utilities is None or confidences is None:
            raise ValueError("model output must include action utilities and confidences")
        if getattr(utilities, "ndim", None) != 2 or utilities.shape[0] != 1:
            raise ValueError("model forecasts must contain exactly one context")
        if getattr(confidences, "shape", None) != getattr(utilities, "shape", None):
            raise ValueError("forecast utility and confidence shapes must match")
        operators = tuple(actions)
        ids = {item.action_id for item in operators}
        if set(action_indices) != ids:
            raise ValueError("action_indices must map every supplied action exactly once")
        forecast_costs: dict[str, float] = {}
        raw_forecasts: dict[str, tuple[float, float]] = {}
        for action_id, index in action_indices.items():
            if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < utilities.shape[1]:
                raise ValueError(f"invalid model action index for {action_id!r}")
            utility = float(utilities[0, index].detach().cpu().item())
            confidence = float(confidences[0, index].detach().cpu().item())
            if not (abs(utility) < float("inf")) or not (0.0 <= confidence <= 1.0):
                raise ValueError("model forecasts must be finite and confidence must be in [0, 1]")
            if not (-1.0 <= utility <= 1.0):
                raise ValueError("native forecast utility must be in [-1, 1]")
            raw_forecasts[action_id] = (utility, confidence)
            corrected_utility, corrected_confidence = self.forecast_calibrator.correct(action_id, utility, confidence)
            forecast_costs[action_id] = (
                (1.0 - corrected_utility) / 2.0
                + (1.0 - corrected_confidence) * 0.25
                + self.forecast_calibrator.strategy_cost(action_id)
            )
        intervention_priorities: dict[str, float] = {}
        intervention_risks: dict[str, float] = {}
        if experience_store is not None:
            if not callable(getattr(experience_store, "load", None)) or store_context is None:
                raise TypeError("experience_store and authenticated store_context are both required")
            if isinstance(min_intervention_examples, bool) or not isinstance(min_intervention_examples, int) or min_intervention_examples < 1:
                raise ValueError("min_intervention_examples must be a positive integer")
            corpus = experience_store.load(context=store_context)
            rewards: dict[str, list[float]] = {item.action_id: [] for item in operators}
            for example in corpus.examples():
                if getattr(example, "rights_verified", False) is not True:
                    continue
                license_id = getattr(example, "license_id", None)
                if not isinstance(license_id, str) or not license_id.strip():
                    continue
                observed = getattr(example, "counterfactual_action_values", None)
                if observed is None:
                    continue
                if not isinstance(observed, Mapping):
                    raise ValueError("stored counterfactual action values must be a mapping")
                for action_id, raw_value in observed.items():
                    if action_id not in rewards:
                        continue
                    if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
                        raise ValueError("stored intervention values must be finite numbers")
                    value = float(raw_value)
                    if not (-1.0 <= value <= 1.0 and value == value and abs(value) < float("inf")):
                        raise ValueError("stored intervention values must be finite and in [-1, 1]")
                    rewards[action_id].append(value)
            for action_id, values in rewards.items():
                count = len(values)
                if count < min_intervention_examples:
                    continue
                mean = sum(values) / count
                variance = sum((value - mean) ** 2 for value in values) / count
                dispersion = variance ** 0.5
                strength = count / (count + min_intervention_examples)
                intervention_priorities[action_id] = 0.5 + strength * (((mean + 1.0) / 2.0) - 0.5)
                intervention_risks[action_id] = strength * min(1.0, dispersion / 2.0)
                forecast_costs[action_id] += intervention_risks[action_id] + (1.0 - intervention_priorities[action_id]) * 0.25
        routes = self.compare_plans(
            known_propositions=known_propositions, goals=goals,
            actions=operators, max_plans=max_plans, context_ref=context_ref,
            action_priorities=dict(action_priorities or {}) | intervention_priorities,
            action_forecast_costs=forecast_costs,
            additional_action_risk_costs=intervention_risks,
        )
        # Only retain a pending forecast when a concrete route was produced;
        # impossible plans must not leak orphaned feedback records.
        if forecast_id is not None and routes:
            self.forecast_calibrator.register(forecast_id, raw_forecasts)
        return routes


    def choose_exploration_action(
        self, current_action: str, *, candidate_values: Mapping[str, float],
        uncertainty: Mapping[str, float], risk_costs: Mapping[str, float],
        verified_counts: Mapping[str, int], exploration_weight: float = 0.20,
        max_risk_cost: float = 0.25, minimum_evidence: int = 2,
    ):
        """Use risk-bounded evidence-aware exploration for the next native decision."""
        return self.forecast_calibrator.choose_exploration_action(
            current_action, candidate_values=candidate_values, uncertainty=uncertainty,
            risk_costs=risk_costs, verified_counts=verified_counts,
            exploration_weight=exploration_weight, max_risk_cost=max_risk_cost,
            minimum_evidence=minimum_evidence,
        )

    def record_strategy_comparison(
        self, comparison_id: str, *, observed_values: Mapping[str, float],
        verified: bool, provenance: str,
    ):
        """Persist verified outcomes for competing actions; planner costs update immediately."""
        return self.forecast_calibrator.observe_alternative_outcomes(
            comparison_id, observed_values=observed_values,
            verified=verified, provenance=provenance,
        )

    def record_forecast_feedback(
        self, forecast_id: str, *, observed_actions: Iterable[str],
        observed_value: float, verified: bool, provenance: str | None,
        error_reason: str = "unspecified",
    ):
        """Persist the verified outcome and its diagnosed cause for future strategy adaptation."""
        return self.forecast_calibrator.observe(
            forecast_id, observed_actions=observed_actions,
            observed_value=observed_value, verified=verified,
            provenance=provenance, error_reason=error_reason,
        )

    def diagnose_action_forecast(self, action_id: str, *, minimum_samples: int = 3):
        """Return the dominant verified failure cause and a conservative strategy adjustment."""
        return self.forecast_calibrator.diagnose(
            action_id, minimum_samples=minimum_samples,
        )

    def induce_relations(self, observations: Iterable[InductionObservation]) -> tuple[RelationProposal, ...]:
        return self.induction_engine.induce(observations)

    def induce_from_episodes(self, *, context_ref: str,
                             verified_event_ids: Iterable[str] = ()) -> tuple[RelationProposal, ...]:
        if self.memory is None or not hasattr(self.memory, "episodic"):
            raise RuntimeError("episode induction requires CognitiveMemory")
        observations = observations_from_episodes(
            self.memory.episodic.all(), context_ref=context_ref,
            verified_event_ids=verified_event_ids,
        )
        return self.induce_relations(observations)

    def learn_from_verified_episode(
        self, episode: Any, *, context_ref: str, context: Any | None = None,
    ) -> tuple[RelationProposal, ...]:
        """Append one authenticated episode, then induce only from verified peers in its scope."""
        from core24k.memory.episodic import Episode
        if not isinstance(episode, Episode):
            raise TypeError("episode must be an Episode")
        if self.memory is None or not callable(getattr(self.memory, "record_verified_episode", None)):
            raise RuntimeError("verified concept induction requires CognitiveMemory")
        self.memory.record_verified_episode(episode, context_ref=context_ref, context=context)
        return self.induce_from_episodes(
            context_ref=context_ref,
            verified_event_ids=self.memory.verified_episode_ids(context_ref=context_ref),
        )

    def evaluate_induced_relation(
        self, proposal: RelationProposal,
        held_out_observations: Iterable[InductionObservation],
    ) -> HypothesisEvaluation:
        return self.hypothesis_evaluator.evaluate(proposal, held_out_observations)

    def accept_induced_relation(
        self, proposal: RelationProposal, *, evaluation: HypothesisEvaluation,
        assertion_id: str, subject_concept_id: str,
        object_concept_id: str, evidence_id: str,
    ):
        if self.memory is None or not hasattr(self.memory, "accept_induced_relation"):
            raise RuntimeError("accepting an induced relation requires CognitiveMemory")
        return self.memory.accept_induced_relation(
            proposal, evaluation=evaluation, assertion_id=assertion_id,
            subject_concept_id=subject_concept_id,
            object_concept_id=object_concept_id, evidence_id=evidence_id,
        )

    def record_action_feedback(
        self, action_id: str, *, prediction_id: str, outcome_id: str,
        expected_outcome: str, observed_outcome: str, created_at: datetime,
        observed_at: datetime, source: str, verified: bool = False,
        provenance: str | None = None, context_ref: str | None = None,
        observed_value: float | None = None, feedback_store=None, context=None,
    ) -> tuple[Prediction, PredictionOutcome]:
        prediction = Prediction(prediction_id, action_id, expected_outcome, created_at, context_ref)
        outcome = PredictionOutcome(
            outcome_id, prediction_id, observed_outcome, observed_at,
            source, verified, provenance, observed_value,
        )
        if (feedback_store is None) != (context is None):
            raise ValueError("feedback_store and authenticated context must be supplied together")
        if feedback_store is not None:
            if not callable(getattr(feedback_store, "append_feedback", None)):
                raise TypeError("feedback_store must provide append_feedback(prediction, outcome, context=...)")
            feedback_store.append_feedback(prediction, outcome, context=context)
        self.learning_ledger.record_prediction(prediction)
        self.learning_ledger.record_outcome(outcome)
        return prediction, outcome

    def persist_verified_action_feedback(
        self, store, context, *, prediction_id: str, example_id: str,
        group_id: str, experience_text: str, license_id: str,
        rights_verified: bool,
    ):
        """Persist a verified ledger outcome as a trainable native experience."""
        return persist_verified_feedback_example(
            self.learning_ledger, store, context,
            prediction_id=prediction_id, example_id=example_id,
            group_id=group_id, experience_text=experience_text,
            license_id=license_id, rights_verified=rights_verified,
        )

    def record_plan(self, plan_id: str, strategy_id: str, plan: GroundedPlan, *,
                    created_at: datetime, context_ref: str | None = None,
                    feedback_store=None, context=None):
        return self.observer.record_plan(
            plan_id, strategy_id, plan, created_at=created_at,
            context_ref=context_ref, feedback_store=feedback_store, context=context,
        )

    def observe_plan(self, plan_id: str, *, outcome_id: str,
                     observed_actions: tuple[str, ...], final_state: WorldState,
                     observed_at: datetime, source: str, verified: bool = False,
                     provenance: str | None = None,
                     observed_value: float | None = None,
                     error_reason: str = "unspecified") -> PlanObservation:
        """Record execution evidence and automatically train a matching pending forecast."""
        if error_reason not in self.forecast_calibrator.ERROR_REASONS:
            raise ValueError(f"error_reason must be one of {sorted(self.forecast_calibrator.ERROR_REASONS)}")
        observation = self.observer.observe(
            plan_id, outcome_id=outcome_id, observed_actions=observed_actions,
            final_state=final_state, observed_at=observed_at, source=source,
            verified=verified, provenance=provenance,
            observed_value=observed_value,
        )
        if (
            verified is True and provenance and observed_value is not None
            and self.forecast_calibrator.has_pending(plan_id)
        ):
            self.forecast_calibrator.observe(
                plan_id, observed_actions=observed_actions,
                observed_value=observed_value, verified=True,
                provenance=provenance, error_reason=error_reason,
            )
        return observation

    def propose_revision(self, plan_id: str, *, proposal_id: str,
                         error_kind: ReasoningErrorKind, diagnosis: str,
                         revised_conclusion: str, created_at: datetime,
                         supporting_evidence_ids: tuple[str, ...] = (),
                         contradicting_evidence_ids: tuple[str, ...] = ()) -> RevisionProposal:
        return self.observer.propose_revision(
            plan_id, self.revisions, proposal_id=proposal_id,
            error_kind=error_kind, diagnosis=diagnosis,
            revised_conclusion=revised_conclusion, created_at=created_at,
            supporting_evidence_ids=supporting_evidence_ids,
            contradicting_evidence_ids=contradicting_evidence_ids,
        )

    def assess_metacognitive_state(self, **signals: Any):
        """Audit confidence and evidence limits before a result is relied upon."""
        from core24k.cognition.metacognition import MetacognitiveController
        controller = getattr(self, "metacognitive_controller", None)
        if controller is None:
            controller = MetacognitiveController()
            self.metacognitive_controller = controller
        return controller.assess(**signals)
