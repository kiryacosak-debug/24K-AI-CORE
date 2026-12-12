from datetime import datetime,timezone
from types import SimpleNamespace
import pytest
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
 c=CognitiveCycle(); ready=Proposition('task','state','ready'); done=Proposition('task','state','done')
 c.beliefs.add(Evidence('proof',ready,'verified',.99,NOW,True,'signed'))
 finish=ActionOperator('finish',frozenset({proposition_fact(ready)}),frozenset({proposition_fact(done)}))
 wait=ActionOperator('wait',frozenset({proposition_fact(ready)}),frozenset({proposition_fact(ready)}))
 a=NativeCognitiveAgent(serving=Serving(m),cycle=c,tokenizer=tok,ontology=ActionOntology('v1',('finish','wait')))
 result=a.reason('task ready',known_propositions=(ready,done),goals=(done,),actions=(finish,wait),plan_id='p1',strategy_id='agent',created_at=NOW)
 assert result.plan.plan.reached_goal and result.selected_action_id=='finish'
 assert abs(sum(v for _,v in result.action_probabilities)-1)<1e-5
 assert any(p.prediction_id == 'p1' for p in c.learning_ledger.predictions())
