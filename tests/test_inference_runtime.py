import hashlib
import pytest
from core24k.contracts import ComponentLicense, EngineCapabilities, GenerationRequest, GenerationResult, ModelInfo, Modality, TaskType
from core24k.factory.manifest import ModelManifest
from core24k.inference.runtime import EngineJobBackend, InferenceRuntime
from core24k.jobs.engine import GenerationJob, JobOperation, JobStatus
from core24k.jobs.worker import BackendFailure
from core24k.registry.models import VerifiedModelRegistry

LICENSE=ComponentLicense("demo","1","Apache-2.0","https://example.invalid/license","weights",True,True)
class DemoEngine:
    def __init__(self,tasks=(TaskType.TEXT_TO_IMAGE,TaskType.IMAGE_EDIT,TaskType.TEXT_TO_VIDEO,TaskType.IMAGE_TO_VIDEO)):
        self.tasks=tasks
        self.calls=[]
    @property
    def info(self):
        return ModelInfo("demo","1",self.tasks,Modality.IMAGE,LICENSE,LICENSE,enabled=True)
    @property
    def capabilities(self):
        return EngineCapabilities("demo-test-engine",Modality.IMAGE,tuple(self.tasks))
    def supports(self,task):
        return task in self.capabilities.tasks
    def generate(self,request):
        self.calls.append(request)
        return GenerationResult("req-1","demo","succeeded",("asset_12345678",))
class Ctx:
    def cancellation_requested(self): return False

def job(operation=JobOperation.GENERATE,payload=None):
    return GenerationJob("job-1","tenant","user",None,operation,payload or {"prompt":"portrait","model_id":"demo"},"hash","idem",JobStatus.RUNNING,1,3,1,1,1)

def registry(tmp_path,engine):
    path=tmp_path/"weights.bin"
    path.write_bytes(b"approved")
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    manifest=ModelManifest("demo","1",engine.tasks,LICENSE,LICENSE,checkpoint_sha256=digest)
    value=VerifiedModelRegistry()
    value.register(manifest,path,engine)
    return value

def test_generate_job_routes_to_verified_engine(tmp_path):
    engine=DemoEngine()
    backend=InferenceRuntime(registry(tmp_path,engine)).backend(JobOperation.GENERATE)
    assert backend.execute(job(),Ctx())=="asset_12345678"
    assert engine.calls[0].task is TaskType.TEXT_TO_IMAGE

def test_edit_and_video_operation_mapping(tmp_path):
    engine=DemoEngine()
    runtime=InferenceRuntime(registry(tmp_path,engine))
    edit=job(JobOperation.EDIT,{"prompt":"change jacket","model_id":"demo","reference_ids":["asset_reference1"]})
    video=job(JobOperation.VIDEO,{"prompt":"animate","model_id":"demo","frames":24,"fps":24})
    assert runtime.backend(JobOperation.EDIT).execute(edit,Ctx())=="asset_12345678"
    assert runtime.backend(JobOperation.VIDEO).execute(video,Ctx())=="asset_12345678"
    assert engine.calls[0].task is TaskType.IMAGE_EDIT
    assert engine.calls[1].task is TaskType.TEXT_TO_VIDEO

def test_unknown_payload_fields_fail_closed(tmp_path):
    engine=DemoEngine()
    backend=InferenceRuntime(registry(tmp_path,engine)).backend(JobOperation.GENERATE)
    with pytest.raises(BackendFailure):
        backend.execute(job(payload={"prompt":"x","model_id":"demo","provider_api_key":"secret"}),Ctx())

def test_engine_result_must_be_private_asset_reference(tmp_path):
    class BadEngine(DemoEngine):
        def generate(self,request):
            return GenerationResult("req-1","demo","ok",("https://provider.example/file.png",))
    engine=BadEngine()
    backend=InferenceRuntime(registry(tmp_path,engine)).backend(JobOperation.GENERATE)
    with pytest.raises(BackendFailure):
        backend.execute(job(),Ctx())

def test_missing_model_fails_without_fallback(tmp_path):
    engine=DemoEngine()
    backend=InferenceRuntime(registry(tmp_path,engine)).backend(JobOperation.GENERATE)
    with pytest.raises(BackendFailure):
        backend.execute(job(payload={"prompt":"x","model_id":"not-installed"}),Ctx())

@pytest.mark.parametrize("payload", [
    {"prompt":"x","model_id":"demo","width":1024.5},
    {"prompt":"x","model_id":"demo","height":True},
    {"prompt":"x","model_id":"demo","seed":False},
    {"prompt":"x","model_id":"demo","frames":"24","fps":24},
    {"prompt":"x","model_id":"demo","reference_ids":"asset_reference1"},
    {"prompt":"x","model_id":"demo","reference_ids":[7]},
    {"prompt":"x","model_id":"demo","face_reference_id":"not a private asset id"},
    {"prompt":"x","model_id":"demo","negative_prompt":17},
    {"prompt":"x","model_id":"demo","parameters":[]},
    {"prompt":"x","model_id":"demo","fps":24},
])
def test_malformed_job_parameters_fail_closed(tmp_path,payload):
    engine=DemoEngine()
    backend=InferenceRuntime(registry(tmp_path,engine)).backend(JobOperation.GENERATE)
    with pytest.raises(BackendFailure):
        backend.execute(job(payload=payload),Ctx())

def test_native_flow_dit_rejects_unsupported_negative_prompt():
    from core24k.inference.adapters import FlowDiTImageEngine
    class Pipe:
        def generate(self,*args,**kwargs):
            raise AssertionError("pipeline must not be called for unsupported conditioning")
    class Sink:
        def store_generated_image(self,*args): return "asset_12345678"
    info=ModelInfo("flow","1",(TaskType.TEXT_TO_IMAGE,),Modality.IMAGE,LICENSE,LICENSE,enabled=True)
    adapter=FlowDiTImageEngine(info,Pipe(),Sink())
    with pytest.raises(ValueError,match="negative-prompt conditioning"):
        adapter.generate(GenerationRequest(task=TaskType.TEXT_TO_IMAGE,prompt="portrait",negative_prompt="blur"))
