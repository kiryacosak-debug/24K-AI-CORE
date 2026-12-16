from datetime import datetime,timedelta,timezone
from types import SimpleNamespace
import pytest
import torch
from core24k.cognition.beliefs import Evidence,Proposition
from core24k.cognition.cycle import CognitiveCycle
from core24k.cognition.projection import proposition_fact
from core24k.cognition.symbolic import ActionOperator
from core24k.data.cognitive_experiences import ActionOntology
from core24k.models.cognitive_core import NativeCognitiveCore
from core24k.cognition.agent import NativeCognitiveAgent
from core24k.tokenization import NativeBPETokenizer
NOW=datetime(2026,12,12,tzinfo=timezone.utc)
class Serving:
 def __init__(self,m): self.s=SimpleNamespace(model=m,version=SimpleNamespace(version='1.0'))
 def snapshot(self): return self.s
def test_neural_scores_enter_grounded_plan_and_plan_is_recorded():
 tok=NativeBPETokenizer.train(['task ready done finish wait'],vocab_size=300)
 m=NativeCognitiveCore(vocab_size=max(300,tok.vocab_size),width=16,depth=1,heads=2,max_sequence_length=32,num_actions=2)
 with torch.no_grad():
  m.action_outcome_confidence_head[-1].weight.zero_()
  m.action_outcome_confidence_head[-1].bias.fill_(8.0)
  m.action_outcome_uncertainty_head[-1].weight.zero_()
  m.action_outcome_uncertainty_head[-1].bias.fill_(-5.0)
 c=CognitiveCycle(); ready=Proposition('task','state','ready'); done=Proposition('task','state','done')
 c.beliefs.add(Evidence('proof',ready,'verified',.99,NOW,True,'signed'))
 finish=ActionOperator('finish',frozenset({proposition_fact(ready)}),frozenset({proposition_fact(done)}))
 wait=ActionOperator('wait',frozenset({proposition_fact(ready)}),frozenset({proposition_fact(ready)}))
 a=NativeCognitiveAgent(serving=Serving(m),cycle=c,tokenizer=tok,ontology=ActionOntology('v1',('finish','wait')))
 result=a.reason('task ready',known_propositions=(ready,done),goals=(done,),actions=(finish,wait),plan_id='p1',strategy_id='agent',created_at=NOW)
 assert result.plan.plan.reached_goal and result.selected_action_id=='finish'
 assert result.decision_deferred is False and result.decision_confidence >= 0.2
 assert abs(sum(v for _,v in result.action_probabilities)-1)<1e-5
 assert any(p.prediction_id == 'p1' for p in c.learning_ledger.predictions())

def test_agent_returns_unreachable_plan_without_recording_false_prediction():
 tok=NativeBPETokenizer.train(['task impossible'],vocab_size=300)
 m=NativeCognitiveCore(vocab_size=max(300,tok.vocab_size),width=16,depth=1,heads=2,max_sequence_length=32,num_actions=1)
 c=CognitiveCycle(); ready=Proposition('task','state','ready'); done=Proposition('task','state','done')
 c.beliefs.add(Evidence('proof2',ready,'verified',.99,NOW,True,'signed'))
 wait=ActionOperator('wait',frozenset({proposition_fact(ready)}),frozenset({proposition_fact(ready)}))
 a=NativeCognitiveAgent(serving=Serving(m),cycle=c,tokenizer=tok,ontology=ActionOntology('v2',('wait',)))
 result=a.reason('task impossible',known_propositions=(ready,done),goals=(done,),actions=(wait,),plan_id='p2',strategy_id='agent',created_at=NOW)
 assert not result.plan.plan.reached_goal
 assert result.plan_recorded is False
 assert all(p.prediction_id != 'p2' for p in c.learning_ledger.predictions())


def test_agent_abstains_from_symbolic_actions_when_neural_confidence_is_low():
 tok=NativeBPETokenizer.train(['task ready done'],vocab_size=300)
 m=NativeCognitiveCore(vocab_size=max(300,tok.vocab_size),width=16,depth=1,heads=2,max_sequence_length=32,num_actions=1)
 with torch.no_grad():
  m.action_outcome_confidence_head[-1].weight.zero_()
  m.action_outcome_confidence_head[-1].bias.fill_(-8.0)
 c=CognitiveCycle(); ready=Proposition('task','state','ready'); done=Proposition('task','state','done')
 c.beliefs.add(Evidence('proof3',ready,'verified',.99,NOW,True,'signed'))
 finish=ActionOperator('finish',frozenset({proposition_fact(ready)}),frozenset({proposition_fact(done)}))
 a=NativeCognitiveAgent(serving=Serving(m),cycle=c,tokenizer=tok,ontology=ActionOntology('v3',('finish',)))
 result=a.reason('task ready',known_propositions=(ready,done),goals=(done,),actions=(finish,),plan_id='p3',strategy_id='agent',created_at=NOW)
 assert result.decision_deferred is True
 assert result.selected_action_id is None
 assert result.plan.plan.reached_goal is False
 assert result.plan_recorded is False
 assert all(p.prediction_id != 'p3' for p in c.learning_ledger.predictions())


def test_cognitive_cycle_fuses_neural_policy_with_verified_action_outcomes():
 c=CognitiveCycle(min_verified_action_examples=3)
 ready=Proposition('task','state','ready')
 c.beliefs.add(Evidence('verified-ready',ready,'verified',.99,NOW,True,'signed'))
 for index in range(4):
  for action, observed in (("unreliable", "failure"), ("reliable", "success")):
   c.record_action_feedback(
    action, prediction_id=f"{action}-{index}", outcome_id=f"{action}-outcome-{index}",
    expected_outcome="success", observed_outcome=observed,
    created_at=NOW, observed_at=NOW+timedelta(minutes=1),
    source="verified-evaluation", verified=True, provenance=f"signed-{action}-{index}",
    observed_value=(-0.8 if observed == "failure" else 0.8),
   )
 bad=Proposition('task','state','bad-route')
 good=Proposition('task','state','good-route')
 done=Proposition('task','state','done')
 unreliable=ActionOperator('unreliable',frozenset({proposition_fact(ready)}),frozenset({proposition_fact(bad)}))
 reliable=ActionOperator('reliable',frozenset({proposition_fact(ready)}),frozenset({proposition_fact(good)}))
 finish_bad=ActionOperator('finish_bad',frozenset({proposition_fact(bad)}),frozenset({proposition_fact(done)}))
 finish_good=ActionOperator('finish_good',frozenset({proposition_fact(good)}),frozenset({proposition_fact(done)}))
 result=c.plan(
  known_propositions=(ready,bad,good,done), goals=(done,),
  actions=(unreliable,reliable,finish_bad,finish_good),
  action_priorities={"unreliable":0.9,"reliable":0.1,"finish_bad":0.5,"finish_good":0.5},
 )
 assert result.plan.actions == ("reliable","finish_good")
