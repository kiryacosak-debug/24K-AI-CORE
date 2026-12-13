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
class NativeCognitiveAgent:
    def __init__(self,*,serving:CognitiveServingRuntime,cycle:CognitiveCycle,tokenizer:NativeBPETokenizer,ontology:ActionOntology)->None:
        if not isinstance(cycle,CognitiveCycle): raise TypeError('cycle must be CognitiveCycle')
        if not isinstance(tokenizer,NativeBPETokenizer): raise TypeError('tokenizer must be NativeBPETokenizer')
        if not isinstance(ontology,ActionOntology): raise TypeError('ontology must be ActionOntology')
        self.serving,self.cycle,self.tokenizer,self.ontology=serving,cycle,tokenizer,ontology
    def reason(self,text:str,*,known_propositions:Sequence[Any],goals:Sequence[Any],actions:Sequence[ActionOperator],plan_id:str,strategy_id:str,created_at:datetime,context:Any=None,visual_inputs:Mapping[str,Tensor]|None=None,images:Tensor|None=None,video_clips:Tensor|None=None,memory_limit:int=8,feedback_store=None)->CognitiveAgentResult:
        if not isinstance(text,str) or not text.strip(): raise ValueError('text must be non-empty')
        if not plan_id or not strategy_id: raise ValueError('plan_id and strategy_id are required')
        if not isinstance(created_at,datetime) or created_at.tzinfo is None: raise ValueError('created_at must be timezone-aware')
        if type(memory_limit)is not int or memory_limit<1: raise ValueError('memory_limit must be positive')
        snap=self.serving.snapshot(); model=snap.model
        if not isinstance(model,NativeCognitiveCore): raise TypeError('snapshot must contain NativeCognitiveCore')
        if model.num_actions!=self.ontology.size: raise ValueError('model action head size does not match ActionOntology')
        if model.vocab_size<self.tokenizer.vocab_size: raise ValueError('tokenizer vocabulary exceeds model vocabulary')
        ids=self.tokenizer.encode(text,add_bos=True,add_eos=True)
        if len(ids)>model.max_sequence_length: ids=ids[:model.max_sequence_length-1]+[self.tokenizer.EOS_ID]
        device=next(model.parameters()).device; tokens=torch.tensor([ids],dtype=torch.long,device=device); mask=torch.ones_like(tokens,dtype=torch.bool)
        visual=None if visual_inputs is None else {k:v.to(device) for k,v in visual_inputs.items()}
        image_batch = None if images is None else images.to(device)
        video_batch = None if video_clips is None else video_clips.to(device)
        memory=None
        if self.cycle.associative_memory is not None:
            if context is None: raise ValueError('authenticated context required for durable memory')
            memory=self.cycle.memory_model_inputs_for_context(
                model=model, context=context, input_ids=tokens,
                attention_mask=mask, visual_inputs=visual,
                images=image_batch, video_clips=video_batch, limit=memory_limit,
            )
            if memory is not None: memory={k:v.to(device) for k,v in memory.items()}
        model.eval()
        with torch.inference_mode():
            out=model(
                tokens, attention_mask=mask, visual_inputs=visual,
                images=image_batch, video_clips=video_batch,
                **(memory or {}),
            )
            probs=torch.softmax(out.action_logits[0].float(),dim=-1)
            if not bool(torch.isfinite(probs).all()) or not bool(torch.isfinite(out.value).all()): raise FloatingPointError('non-finite cognitive output')
        scores=tuple((a,float(probs[i].item())) for i,a in enumerate(self.ontology.action_ids))
        unknown={a.action_id for a in actions}-set(self.ontology.action_ids)
        if unknown: raise ValueError(f'actions absent from ontology: {sorted(unknown)}')
        decision_confidence = (
            float(out.decision_confidence[0].item())
            if out.decision_confidence is not None else 1.0
        )
        decision_deferred = (
            bool(out.decision_defer[0].item())
            if out.decision_defer is not None else False
        )
        # A low-confidence neural policy cannot authorize an action plan.
        # The symbolic planner receives no operators until confidence recovers.
        permitted_actions = () if decision_deferred else actions
        plan=self.cycle.plan(
            known_propositions=known_propositions, goals=goals,
            actions=permitted_actions,
            action_priorities={} if decision_deferred else dict(scores),
            context_ref=plan_id,
        )
        recorded = plan.plan.reached_goal and not decision_deferred
        if recorded:
            self.cycle.record_plan(
                plan_id, strategy_id, plan, created_at=created_at,
                context_ref=plan_id, feedback_store=feedback_store,
                context=context if feedback_store is not None else None,
            )
        att=None if out.memory_attention is None else tuple(float(x) for x in out.memory_attention[0].cpu().tolist())
        selected_action = None if decision_deferred or not plan.plan.actions else plan.plan.actions[0]
        return CognitiveAgentResult(snap.version.version,plan_id,plan,selected_action,scores,float(out.value[0].item()),att,recorded,decision_confidence,decision_deferred)
