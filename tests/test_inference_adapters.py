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


def test_native_flow_dit_factory_builds_pipeline_from_exact_components(monkeypatch):
    from core24k.pipeline import image as image_module
    from core24k.inference.adapters import FlowDiTImageEngine

    class FakePipeline:
        def __init__(self, model, autoencoder, text_encoder, compatibility):
            self.model = model
            self.autoencoder = autoencoder
            self.text_encoder = text_encoder
            self.compatibility = compatibility
        def generate(self, *args, **kwargs):
            return SimpleNamespace(images=["pixels"])

    monkeypatch.setattr(image_module, "ImageGenerationPipeline", FakePipeline)
    model, vae, encoder, compatibility = object(), object(), object(), object()
    factory = EngineAdapterFactory()
    factory.register_native_flow_dit()
    engine = factory.build(
        "24k-flow-dit", info=info(), model=model, autoencoder=vae,
        text_encoder=encoder, compatibility=compatibility, asset_sink=Sink(),
    )
    assert isinstance(engine, FlowDiTImageEngine)
    assert engine.pipeline.model is model
    assert engine.pipeline.autoencoder is vae
    assert engine.pipeline.text_encoder is encoder
    assert engine.pipeline.compatibility is compatibility


def test_verified_factory_registration_loads_then_builds_then_registers(tmp_path, monkeypatch):
    import hashlib
    from types import SimpleNamespace
    from core24k.pipeline import image as image_module
    from core24k.pipeline import compatibility as compatibility_module
    from core24k.contracts import ComponentLicense, TaskType
    from core24k.factory.manifest import ModelManifest
    from core24k.registry.checkpoints import CheckpointLoadReport
    from core24k.registry.models import VerifiedModelRegistry

    class FakePipeline:
        def __init__(self, model, autoencoder, text_encoder, compatibility):
            self.model = model
            self.autoencoder = autoencoder
            self.text_encoder = text_encoder
            self.compatibility = compatibility
        def generate(self, *args, **kwargs):
            return SimpleNamespace(images=["pixels"])

    class FakeLoader:
        def __init__(self):
            self.called = False
        def load_flow_dit(self, path, *, model, manifest):
            self.called = True
            return CheckpointLoadReport(
                manifest.model_id, manifest.version, "24k-flow-dit", "1",
                manifest.checkpoint_sha256, 8, 1, 1,
            )

    monkeypatch.setattr(image_module, "ImageGenerationPipeline", FakePipeline)
    monkeypatch.setattr(compatibility_module, "validate_image_stack", lambda *args: None)
    checkpoint = tmp_path / "weights.pt"
    checkpoint.write_bytes(b"approved weights")
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    license = ComponentLicense(
        "approved", "1", "MIT", "https://example.invalid/license",
        "weights", True, True,
    )
    manifest = ModelManifest(
        "native-demo", "1", (TaskType.TEXT_TO_IMAGE,),
        license, license, checkpoint_sha256=digest,
    )
    model, vae, encoder = object(), object(), object()
    compatibility = SimpleNamespace(
        architecture_id="24k-flow-dit", model_id="native-demo",
        model_version="1", checkpoint_sha256=digest,
    )
    model_info = ModelInfo(
        "native-demo", "1", (TaskType.TEXT_TO_IMAGE,), Modality.IMAGE,
        license, license, enabled=True,
    )
    loader = FakeLoader()
    factory = EngineAdapterFactory()
    factory.register_native_flow_dit()
    registry = VerifiedModelRegistry()
    registered, report = factory.register_verified_flow_dit(
        registry, manifest, str(checkpoint),
        info=model_info, model=model, autoencoder=vae,
        text_encoder=encoder, compatibility=compatibility,
        asset_sink=Sink(), loader=loader,
    )
    assert loader.called
    assert report.model_id == "native-demo"
    assert registered.engine.pipeline.model is model
    assert registry.resolve("native-demo", TaskType.TEXT_TO_IMAGE) is registered.engine


def test_verified_factory_rejects_non_native_architecture_before_loading():
    from types import SimpleNamespace
    factory = EngineAdapterFactory()
    factory.register_native_flow_dit()
    compatibility = SimpleNamespace(
        architecture_id="other", model_id="x", model_version="1",
        checkpoint_sha256="0" * 64,
    )
    manifest = SimpleNamespace(model_id="x", version="1", checkpoint_sha256="0" * 64)
    with pytest.raises(ValueError, match="native registration"):
        factory.register_verified_flow_dit(
            object(), manifest, "unused", info=info(), model=object(),
            autoencoder=object(), text_encoder=object(),
            compatibility=compatibility, asset_sink=Sink(),
        )


class VisualResolver:
    def __init__(self): self.requests=[]
    def resolve_visual_inputs(self,request):
        self.requests.append(request)
        return {"visual_inputs":{"pose":"pose_tensor","identity":"face_tensor"}}

def test_pose_and_face_references_are_resolved_and_forwarded():
    pipeline=Pipeline()
    resolver=VisualResolver()
    engine=FlowDiTImageEngine(info(),pipeline,Sink(),visual_reference_resolver=resolver)
    request=GenerationRequest(
        TaskType.TEXT_TO_IMAGE,"portrait",pose_reference_id="pose_ref123",
        face_reference_id="face_ref123",width=512,height=512,
    )
    engine.generate(request)
    assert resolver.requests == [request]
    assert pipeline.calls[0][1]["visual_inputs"] == {"pose":"pose_tensor","identity":"face_tensor"}

def test_visual_references_fail_closed_without_resolver():
    engine=FlowDiTImageEngine(info(),Pipeline(),Sink())
    request=GenerationRequest(TaskType.TEXT_TO_IMAGE,"portrait",face_reference_id="face_ref123")
    with pytest.raises(ValueError,match="visual reference resolver"):
        engine.generate(request)

def test_image_edit_requires_source_reference():
    engine=FlowDiTImageEngine(info((TaskType.IMAGE_EDIT,)),Pipeline(),Sink(),edit_resolver=Resolver())
    with pytest.raises(ValueError,match="source reference"):
        engine.generate(GenerationRequest(TaskType.IMAGE_EDIT,"change coat"))

def test_generic_image_reference_fails_closed_without_resolver():
    engine=FlowDiTImageEngine(info(),Pipeline(),Sink())
    request=GenerationRequest(TaskType.TEXT_TO_IMAGE,"portrait",reference_ids=("asset_ref123",))
    with pytest.raises(ValueError,match="visual reference resolver"):
        engine.generate(request)


def test_image_edit_combines_private_source_mask_with_face_and_pose_conditioning():
    pipeline = Pipeline()
    visual = VisualResolver()
    engine = FlowDiTImageEngine(
        info((TaskType.IMAGE_EDIT,)), pipeline, Sink(),
        edit_resolver=Resolver(), visual_reference_resolver=visual,
    )
    request = GenerationRequest(
        TaskType.IMAGE_EDIT, "change background",
        reference_ids=("source_asset123", "mask_asset123"),
        face_reference_id="face_ref123", pose_reference_id="pose_ref123",
    )
    engine.generate(request)
    kwargs = pipeline.calls[0][1]
    assert kwargs["source_images"] == "source"
    assert kwargs["edit_mask"] == "mask"
    assert kwargs["visual_inputs"] == {"pose": "pose_tensor", "identity": "face_tensor"}
    assert visual.requests == [request]
