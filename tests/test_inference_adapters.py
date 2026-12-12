from types import SimpleNamespace
import pytest
from core24k.contracts import ComponentLicense, GenerationRequest, ModelInfo, Modality, TaskType
from core24k.inference.adapters import EngineAdapterFactory, FlowDiTImageEngine

LIC=ComponentLicense("demo","1","Apache-2.0","https://example.invalid","weights",True,True)
def info(tasks=(TaskType.TEXT_TO_IMAGE,)):
    return ModelInfo("flow-demo","1",tasks,Modality.IMAGE,LIC,LIC,enabled=True)

class Pipeline:
    def __init__(self): self.calls=[]
    def generate(self,prompts,**kwargs):
        self.calls.append((prompts,kwargs))
        return SimpleNamespace(images=["pixels"])
class Sink:
    def store_generated_image(self,image,request,model_id):
        assert image=="pixels"
        return "asset_abcdefgh"
class Resolver:
    def resolve_edit_inputs(self,request):
        return {"source_images":"source","edit_mask":"mask"}

def test_flow_dit_adapter_persists_private_asset():
    pipeline=Pipeline()
    engine=FlowDiTImageEngine(info(),pipeline,Sink())
    request=GenerationRequest(TaskType.TEXT_TO_IMAGE,"portrait",width=512,height=512)
    result=engine.generate(request)
    assert result.artifacts==("asset_abcdefgh",)
    assert pipeline.calls[0][1]["steps"]==30

def test_edit_requires_reference_resolver_and_mask_inputs():
    with pytest.raises(ValueError):
        FlowDiTImageEngine(info((TaskType.IMAGE_EDIT,)),Pipeline(),Sink())
    pipeline=Pipeline()
    engine=FlowDiTImageEngine(info((TaskType.IMAGE_EDIT,)),pipeline,Sink(),edit_resolver=Resolver())
    result=engine.generate(GenerationRequest(TaskType.IMAGE_EDIT,"change coat",reference_ids=("asset_ref123",)))
    assert result.status=="succeeded"
    assert pipeline.calls[0][1]["source_images"]=="source"

def test_factory_is_explicit_and_rejects_unknown_architecture():
    factory=EngineAdapterFactory()
    factory.register("flow_dit",lambda **kw: FlowDiTImageEngine(info(),Pipeline(),Sink()))
    assert factory.build("flow_dit").info.model_id=="flow-demo"
    with pytest.raises(LookupError):
        factory.build("uninstalled_architecture")

def test_factory_rejects_duplicate_and_bad_engine():
    factory=EngineAdapterFactory()
    factory.register("flow_dit",lambda **kw: FlowDiTImageEngine(info(),Pipeline(),Sink()))
    with pytest.raises(ValueError):
        factory.register("flow_dit",lambda **kw: None)
    other=EngineAdapterFactory()
    other.register("fake_engine",lambda **kw: object())
    with pytest.raises(TypeError):
        other.build("fake_engine")

def test_steps_are_bounded():
    engine=FlowDiTImageEngine(info(),Pipeline(),Sink())
    with pytest.raises(ValueError):
        engine.generate(GenerationRequest(TaskType.TEXT_TO_IMAGE,"portrait",parameters={"steps":999}))
