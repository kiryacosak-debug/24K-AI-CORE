from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime
from typing import Any,Mapping,Sequence
import torch
from torch import Tensor
from core24k.cognition.cycle import CognitiveCycle
from core24k.cognition.planning import GroundedPlan
from core24k.cognition.symbolic import ActionOperator
from core24k.data.cognitive_experiences import ActionOntology
from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.cognition.serving import CognitiveServingRuntime
from core24k.tokenization import NativeBPETokenizer
@dataclass(frozen=True)
class CognitiveGenerationResult:
    model_version: str
    text: str
    token_ids: tuple[int, ...]
    generated_tokens: int


@dataclass(frozen=True)
class CognitiveAgentResult:
    model_version:str
    plan_id:str
    plan:GroundedPlan
    selected_action_id:str|None
    action_probabilities:tuple[tuple[str,float],...]
    value_estimate:float
    memory_attention:tuple[float,...]|None
    plan_recorded:bool
    decision_confidence:float
    decision_deferred:bool
    metacognitive_assessment:Any|None=None
def _visual_prefix_length(
    model: NativeCognitiveCore,
    visual_inputs: Mapping[str, Tensor] | None,
    images: Tensor | None,
    video_clips: Tensor | None,
    audio_waveforms: Tensor | None,
    semantic_node_features: Tensor | None = None,
) -> int:
    """Count perception tokens before budgeting the shared causal context."""
    count = 0
    if images is not None:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("images must have shape [batch,3,height,width]")
        patch = model.vision_encoder.patch_size
        if images.shape[-2] % patch or images.shape[-1] % patch:
            raise ValueError("image height and width must be divisible by vision patch size")
        count += (images.shape[-2] // patch) * (images.shape[-1] // patch)
    if video_clips is not None:
        if video_clips.ndim != 5 or video_clips.shape[1] != 3:
            raise ValueError("video_clips must have shape [batch,3,frames,height,width]")
        spatial = model.video_encoder.patch_size
        temporal = model.video_encoder.temporal_patch_size
        if (
            video_clips.shape[2] % temporal
            or video_clips.shape[3] % spatial
            or video_clips.shape[4] % spatial
        ):
            raise ValueError("video frames and dimensions must align with native tubelet patches")
        count += (
            video_clips.shape[2] // temporal
            * (video_clips.shape[3] // spatial)
            * (video_clips.shape[4] // spatial)
        )
    if audio_waveforms is not None:
        if audio_waveforms.ndim != 2:
            raise ValueError("audio_waveforms must have shape [batch, samples]")
        count += model.audio_encoder.token_count(int(audio_waveforms.shape[1]))
    if semantic_node_features is not None:
        if semantic_node_features.ndim != 3 or semantic_node_features.shape[-1] != model.width:
            raise ValueError("semantic_node_features must have shape [batch,nodes,model_width]")
        count += semantic_node_features.shape[1]
    if visual_inputs is not None:
        if model.visual_tokenizer is None:
            raise ValueError("visual inputs supplied but no visual branches are configured")
        contexts, _ = model.visual_tokenizer(visual_inputs)
        count += sum(tokens.shape[1] for tokens in contexts.values())
    return count


def _fit_prompt_tokens(token_ids: list[int], budget: int, bos_token_id: int) -> list[int]:
    if budget < 1:
        raise ValueError("visual and memory context leave no room for text tokens")
    if len(token_ids) <= budget:
        return token_ids
    if budget == 1:
        return [bos_token_id]
    return [bos_token_id, *token_ids[-(budget - 1):]]


class NativeCognitiveAgent:
    def __init__(self,*,serving:CognitiveServingRuntime,cycle:CognitiveCycle,tokenizer:NativeBPETokenizer,ontology:ActionOntology)->None:
        if not isinstance(cycle,CognitiveCycle): raise TypeError('cycle must be CognitiveCycle')
        if not isinstance(tokenizer,NativeBPETokenizer): raise TypeError('tokenizer must be NativeBPETokenizer')
        if not isinstance(ontology,ActionOntology): raise TypeError('ontology must be ActionOntology')
        self.serving,self.cycle,self.tokenizer,self.ontology=serving,cycle,tokenizer,ontology
    def reason(self,text:str,*,known_propositions:Sequence[Any],goals:Sequence[Any],actions:Sequence[ActionOperator],plan_id:str,strategy_id:str,created_at:datetime,context:Any=None,visual_inputs:Mapping[str,Tensor]|None=None,images:Tensor|None=None,video_clips:Tensor|None=None,audio_waveforms:Tensor|None=None,semantic_node_features:Tensor|None=None,semantic_edge_index:Tensor|None=None,semantic_relation_ids:Tensor|None=None,semantic_node_mask:Tensor|None=None,semantic_edge_mask:Tensor|None=None,memory_limit:int=8,feedback_store=None,learning_context_ref:str|None=None)->CognitiveAgentResult:
        if not isinstance(text,str) or not text.strip(): raise ValueError('text must be non-empty')
        if not plan_id or not strategy_id: raise ValueError('plan_id and strategy_id are required')
        if not isinstance(created_at,datetime) or created_at.tzinfo is None: raise ValueError('created_at must be timezone-aware')
        if type(memory_limit)is not int or memory_limit<1: raise ValueError('memory_limit must be positive')
        if learning_context_ref is not None and (not isinstance(learning_context_ref, str) or not learning_context_ref.strip()): raise ValueError('learning_context_ref must be a non-empty string when supplied')
        learning_scope = learning_context_ref.strip() if learning_context_ref is not None else plan_id
        snap=self.serving.snapshot(); model=snap.model
        if not isinstance(model,NativeCognitiveCore): raise TypeError('snapshot must contain NativeCognitiveCore')
        if model.num_actions!=self.ontology.size: raise ValueError('model action head size does not match ActionOntology')
        if model.vocab_size<self.tokenizer.vocab_size: raise ValueError('tokenizer vocabulary exceeds model vocabulary')
        device=next(model.parameters()).device
        visual=None if visual_inputs is None else {k:v.to(device) for k,v in visual_inputs.items()}
        image_batch = None if images is None else images.to(device)
        video_batch = None if video_clips is None else video_clips.to(device)
        audio_batch = None if audio_waveforms is None else audio_waveforms.to(device)
        graph_nodes = None if semantic_node_features is None else semantic_node_features.to(device)
        graph_edges = None if semantic_edge_index is None else semantic_edge_index.to(device)
        graph_relations = None if semantic_relation_ids is None else semantic_relation_ids.to(device)
        graph_node_mask = None if semantic_node_mask is None else semantic_node_mask.to(device)
        graph_edge_mask = None if semantic_edge_mask is None else semantic_edge_mask.to(device)
        visual_tokens = _visual_prefix_length(
            model, visual, image_batch, video_batch, audio_batch, graph_nodes,
        )
        memory_reserve = memory_limit if self.cycle.associative_memory is not None else 0
        text_budget = model.max_sequence_length - visual_tokens - memory_reserve
        ids = _fit_prompt_tokens(
            self.tokenizer.encode(text, add_bos=True, add_eos=True),
            text_budget, self.tokenizer.BOS_ID,
        )
        tokens=torch.tensor([ids],dtype=torch.long,device=device); mask=torch.ones_like(tokens,dtype=torch.bool)
        memory=None
        if self.cycle.associative_memory is not None:
            if context is None: raise ValueError('authenticated context required for durable memory')
            memory=self.cycle.memory_model_inputs_for_context(
                model=model, context=context, input_ids=tokens,
                attention_mask=mask, visual_inputs=visual,
                images=image_batch, video_clips=video_batch, audio_waveforms=audio_batch, limit=memory_limit,
            )
            if memory is not None: memory={k:v.to(device) for k,v in memory.items()}
        unknown={a.action_id for a in actions}-set(self.ontology.action_ids)
        if unknown: raise ValueError(f'actions absent from ontology: {sorted(unknown)}')
        strategy_features = torch.zeros((1, model.num_actions, 3), dtype=torch.float32, device=device)
        if actions:
            learned_priorities, evidence_counts = self.cycle.learning_planner.action_priorities(
                actions, context_ref=learning_scope,
            )
            learned_risks = self.cycle.learning_planner.action_risk_costs(
                actions, context_ref=learning_scope,
            )
            minimum_support = self.cycle.learning_planner.min_verified_examples
            for action in actions:
                index = self.ontology.action_ids.index(action.action_id)
                count = evidence_counts[action.action_id]
                strength = count / (count + minimum_support) if count else 0.0
                strategy_features[0, index] = torch.tensor(
                    (learned_priorities[action.action_id], learned_risks[action.action_id], strength),
                    dtype=torch.float32, device=device,
                )
        model.eval()
        with torch.inference_mode():
            out=model(
                tokens, attention_mask=mask, visual_inputs=visual,
                images=image_batch, video_clips=video_batch, audio_waveforms=audio_batch,
                semantic_node_features=graph_nodes,
                semantic_edge_index=graph_edges,
                semantic_relation_ids=graph_relations,
                semantic_node_mask=graph_node_mask,
                semantic_edge_mask=graph_edge_mask,
                strategy_features=strategy_features,
                **(memory or {}),
            )
            probs=torch.softmax(out.action_logits[0].float(),dim=-1)
            if not bool(torch.isfinite(probs).all()) or not bool(torch.isfinite(out.value).all()): raise FloatingPointError('non-finite cognitive output')
        scores=tuple((a,float(probs[i].item())) for i,a in enumerate(self.ontology.action_ids))
        decision_confidence = (
            float(out.decision_confidence[0].item())
            if out.decision_confidence is not None else 1.0
        )
        decision_deferred = (
            bool(out.decision_defer[0].item())
            if out.decision_defer is not None else False
        )
        # Reconcile the neural confidence signal with explicit, sourced beliefs.
        # The metacognitive gate can only restrict autonomy, never authorize
        # unsupported actions or mutate the underlying belief ledger.
        evidence_records = tuple(
            evidence
            for proposition in known_propositions
            for evidence in self.cycle.beliefs.evidence_for(proposition)
        )
        source_count = len({item.source.casefold() for item in evidence_records if item.supports})
        contested_count = sum(
            1 for proposition in known_propositions
            if self.cycle.beliefs.assess(proposition).status.value == "contested"
        )
        metacognitive_assessment = self.cycle.assess_metacognitive_state(
            confidence=decision_confidence,
            evidence_count=sum(1 for item in evidence_records if item.supports),
            independent_source_count=source_count,
            unresolved_conflicts=contested_count,
            output_finite=bool(torch.isfinite(probs).all()) and bool(torch.isfinite(out.value).all()),
        )
        decision_deferred = decision_deferred or (
            metacognitive_assessment.disposition.value != "proceed"
        )
        # A low-confidence or weakly grounded policy cannot authorize a plan.
        # The symbolic planner receives no operators until evidence recovers.
        permitted_actions = () if decision_deferred else actions
        if decision_deferred or not permitted_actions:
            plan=self.cycle.plan(
                known_propositions=known_propositions, goals=goals,
                actions=permitted_actions, action_priorities={},
                context_ref=learning_scope,
            )
        else:
            action_indices = {
                action.action_id: self.ontology.action_ids.index(action.action_id)
                for action in permitted_actions
            }
            alternatives = self.cycle.compare_plans_with_model_forecasts(
                model_output=out,
                action_indices=action_indices,
                known_propositions=known_propositions,
                goals=goals,
                actions=permitted_actions,
                max_plans=3,
                context_ref=learning_scope,
                forecast_id=plan_id,
                action_priorities=dict(scores),
            )
            plan = alternatives[0] if alternatives else self.cycle.plan(
                known_propositions=known_propositions,
                goals=goals,
                actions=permitted_actions,
                action_priorities=dict(scores),
                context_ref=learning_scope,
            )
        recorded = plan.plan.reached_goal and not decision_deferred
        if recorded:
            self.cycle.record_plan(
                plan_id, strategy_id, plan, created_at=created_at,
                context_ref=learning_scope, feedback_store=feedback_store,
                context=context if feedback_store is not None else None,
            )
        att=None if out.memory_attention is None else tuple(float(x) for x in out.memory_attention[0].cpu().tolist())
        selected_action = None if decision_deferred or not plan.plan.actions else plan.plan.actions[0]
        return CognitiveAgentResult(snap.version.version,plan_id,plan,selected_action,scores,float(out.value[0].item()),att,recorded,decision_confidence,decision_deferred,metacognitive_assessment)

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 128,
        context: Any = None,
        visual_inputs: Mapping[str, Tensor] | None = None,
        images: Tensor | None = None,
        video_clips: Tensor | None = None,
        audio_waveforms: Tensor | None = None,
        semantic_node_features: Tensor | None = None,
        semantic_edge_index: Tensor | None = None,
        semantic_relation_ids: Tensor | None = None,
        semantic_node_mask: Tensor | None = None,
        semantic_edge_mask: Tensor | None = None,
        memory_limit: int = 8,
        temperature: float = 1.0,
        top_k: int = 0,
        do_sample: bool = False,
    ) -> CognitiveGenerationResult:
        """Generate a continuation using native weights and retrieved experience."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be non-empty")
        if type(memory_limit) is not int or memory_limit < 1:
            raise ValueError("memory_limit must be positive")
        snapshot = self.serving.snapshot()
        model = snapshot.model
        if not isinstance(model, NativeCognitiveCore):
            raise TypeError("snapshot must contain NativeCognitiveCore")
        if model.vocab_size < self.tokenizer.vocab_size:
            raise ValueError("tokenizer vocabulary exceeds model vocabulary")
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a non-negative integer")
        device = next(model.parameters()).device
        visual = None if visual_inputs is None else {
            name: value.to(device) for name, value in visual_inputs.items()
        }
        image_batch = None if images is None else images.to(device)
        video_batch = None if video_clips is None else video_clips.to(device)
        audio_batch = None if audio_waveforms is None else audio_waveforms.to(device)
        graph_nodes = None if semantic_node_features is None else semantic_node_features.to(device)
        graph_edges = None if semantic_edge_index is None else semantic_edge_index.to(device)
        graph_relations = None if semantic_relation_ids is None else semantic_relation_ids.to(device)
        graph_node_mask = None if semantic_node_mask is None else semantic_node_mask.to(device)
        graph_edge_mask = None if semantic_edge_mask is None else semantic_edge_mask.to(device)
        visual_tokens = _visual_prefix_length(
            model, visual, image_batch, video_batch, audio_batch, graph_nodes,
        )
        memory_reserve = memory_limit if self.cycle.associative_memory is not None else 0
        text_budget = (
            model.max_sequence_length - visual_tokens - memory_reserve - max_new_tokens
        )
        token_ids = _fit_prompt_tokens(
            self.tokenizer.encode(prompt, add_bos=True),
            text_budget, self.tokenizer.BOS_ID,
        )
        input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
        mask = torch.ones_like(input_ids, dtype=torch.bool)
        memory = None
        if self.cycle.associative_memory is not None:
            if context is None:
                raise ValueError("authenticated context required for durable memory")
            memory = self.cycle.memory_model_inputs_for_context(
                model=model, context=context, input_ids=input_ids,
                attention_mask=mask, visual_inputs=visual,
                images=image_batch, video_clips=video_batch, audio_waveforms=audio_batch, limit=memory_limit,
            )
            if memory is not None:
                memory = {name: value.to(device) for name, value in memory.items()}
        # Generation is inference-only. Keep it in eval mode and disable autograd
        # so each conversational turn does not retain a training graph in memory.
        model.eval()
        with torch.inference_mode():
            generated = model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                attention_mask=mask,
                visual_inputs=visual,
                images=image_batch,
                video_clips=video_batch,
                audio_waveforms=audio_batch,
                semantic_node_features=graph_nodes,
                semantic_edge_index=graph_edges,
                semantic_relation_ids=graph_relations,
                semantic_node_mask=graph_node_mask,
                semantic_edge_mask=graph_edge_mask,
                **(memory or {}),
                temperature=temperature,
                top_k=top_k,
                do_sample=do_sample,
                eos_token_id=self.tokenizer.EOS_ID,
            )
        continuation = tuple(int(value) for value in generated[0, len(token_ids):].tolist())
        return CognitiveGenerationResult(
            model_version=snapshot.version.version,
            # Byte-level generation may stop mid-codepoint at the token
            # budget; replace incomplete UTF-8 fragments instead of failing.
            text=self.tokenizer.decode(continuation, errors="replace"),
            token_ids=continuation,
            generated_tokens=len(continuation),
        )
