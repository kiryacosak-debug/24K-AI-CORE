"""Native neural-to-symbolic cognitive agent orchestration."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor

from core24k.cognition.cycle import CognitiveCycle
from core24k.cognition.planning import GroundedPlan
from core24k.cognition.symbolic import ActionOperator
from core24k.data.cognitive_experiences import ActionOntology
from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.runtime.cognitive_serving import CognitiveServingRuntime
from core24k.tokenization import NativeBPETokenizer


@dataclass(frozen=True)
class CognitiveAgentResult:
    """Auditable output of one inference-and-planning pass; no action is executed."""
    model_version: str
    plan_id: str
    plan: GroundedPlan
    selected_action_id: str | None
    action_probabilities: tuple[tuple[str, float], ...]
    value_estimate: float
    memory_attention: tuple[float, ...] | None


class NativeCognitiveAgent:
    """Connect native language/action inference, associative memory and grounded planning.

    Neural scores guide tie-breaking between symbolic actions. They cannot
    override belief evidence, hard constraints, planner preconditions or search
    bounds. The component proposes and records plans; it never executes tools.
    """

    def __init__(
        self, *, serving: CognitiveServingRuntime, cycle: CognitiveCycle,
        tokenizer: NativeBPETokenizer, ontology: ActionOntology,
    ) -> None:
        if not isinstance(cycle, CognitiveCycle):
            raise TypeError("cycle must be a CognitiveCycle")
        if not isinstance(tokenizer, NativeBPETokenizer):
            raise TypeError("tokenizer must be a NativeBPETokenizer")
        if not isinstance(ontology, ActionOntology):
            raise TypeError("ontology must be an ActionOntology")
        self.serving = serving
        self.cycle = cycle
        self.tokenizer = tokenizer
        self.ontology = ontology

    def reason(
        self, text: str, *, known_propositions: Sequence[Any],
        goals: Sequence[Any], actions: Sequence[ActionOperator],
        plan_id: str, strategy_id: str, created_at: datetime,
        context: Any = None, visual_inputs: Mapping[str, Tensor] | None = None,
        memory_limit: int = 8,
    ) -> CognitiveAgentResult:
        """Infer action preferences, retrieve relevant memory, and produce a grounded plan."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        if not isinstance(plan_id, str) or not plan_id.strip():
            raise ValueError("plan_id must be non-empty")
        if not isinstance(strategy_id, str) or not strategy_id.strip():
            raise ValueError("strategy_id must be non-empty")
        if not isinstance(created_at, datetime) or created_at.tzinfo is None:
            raise ValueError("created_at must be timezone-aware")
        if type(memory_limit) is not int or memory_limit < 1:
            raise ValueError("memory_limit must be a positive integer")

        snapshot = self.serving.snapshot()
        model = snapshot.model
        if not isinstance(model, NativeCognitiveCore):
            raise TypeError("serving snapshot must contain NativeCognitiveCore")
        if model.num_actions != self.ontology.size:
            raise ValueError("model action head size does not match the supplied ActionOntology")
        if model.vocab_size < self.tokenizer.vocab_size:
            raise ValueError("native tokenizer vocabulary exceeds the active model vocabulary")

        token_ids = self.tokenizer.encode(text, add_bos=True, add_eos=True)
        if len(token_ids) > model.max_sequence_length:
            token_ids = token_ids[:model.max_sequence_length - 1] + [self.tokenizer.EOS_ID]
        device = next(model.parameters()).device
        input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
        attention_mask = torch.ones_like(input_ids, dtype=torch.bool, device=device)
        visual = dict(visual_inputs) if visual_inputs is not None else None
        if visual is not None:
            visual = {name: value.to(device) for name, value in visual.items()}

        memory_inputs = None
        if self.cycle.associative_memory is not None:
            if context is None:
                raise ValueError("authenticated PrincipalContext is required for durable memory retrieval")
            memory_inputs = self.cycle.memory_model_inputs_for_context(
                model=model, context=context, input_ids=input_ids,
                attention_mask=attention_mask, visual_inputs=visual,
                limit=memory_limit,
            )
            if memory_inputs is not None:
                memory_inputs = {
                    name: value.to(device=device) for name, value in memory_inputs.items()
                }

        model.eval()
        with torch.inference_mode():
            output = model(
                input_ids, attention_mask=attention_mask,
                visual_inputs=visual, **(memory_inputs or {}),
            )
            probabilities = torch.softmax(output.action_logits[0].float(), dim=-1)
            if not bool(torch.isfinite(probabilities).all()) or not bool(torch.isfinite(output.value).all()):
                raise FloatingPointError("native cognitive model returned non-finite decision values")

        action_probabilities = tuple(
            (action_id, float(probabilities[index].item()))
            for index, action_id in enumerate(self.ontology.action_ids)
        )
        priorities = {action_id: score for action_id, score in action_probabilities}
        action_ids = {item.action_id for item in actions}
        unknown = action_ids - set(self.ontology.action_ids)
        if unknown:
            raise ValueError(f"planner actions are absent from ActionOntology: {sorted(unknown)}")

        grounded_plan = self.cycle.plan(
            known_propositions=known_propositions, goals=goals, actions=actions,
            action_priorities=priorities, context_ref=plan_id,
        )
        self.cycle.record_plan(
            plan_id, strategy_id, grounded_plan, created_at=created_at,
            context_ref=plan_id,
        )
        selected = grounded_plan.plan.actions[0] if grounded_plan.plan.actions else None
        memory_attention = (
            tuple(float(value) for value in output.memory_attention[0].detach().cpu().tolist())
            if output.memory_attention is not None else None
        )
        return CognitiveAgentResult(
            model_version=snapshot.version.version,
            plan_id=plan_id,
            plan=grounded_plan,
            selected_action_id=selected,
            action_probabilities=action_probabilities,
            value_estimate=float(output.value[0].item()),
            memory_attention=memory_attention,
        )
