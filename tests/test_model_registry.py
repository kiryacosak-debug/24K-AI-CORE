import hashlib
import pytest
from core24k.contracts import ComponentLicense, GenerationRequest, GenerationResult, ModelInfo, Modality, TaskType
from core24k.factory.manifest import ModelManifest
from core24k.registry.models import VerifiedModelRegistry

LICENSE=ComponentLicense("demo","1","Apache-2.0","https://example.invalid/license","weights",True,True)
class Engine:
    @property
    def info(self):
        return ModelInfo("demo","1",(TaskType.TEXT_TO_IMAGE,),Modality.IMAGE,LICENSE,LICENSE,enabled=True)
    def supports(self,task):
        return task is TaskType.TEXT_TO_IMAGE
    def generate(self,request):
        return GenerationResult("r","demo","ok")

def manifest(path):
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    return ModelManifest("demo","1",(TaskType.TEXT_TO_IMAGE,),LICENSE,LICENSE,checkpoint_sha256=digest)

def test_register_verifies_checksum_and_resolves_task(tmp_path):
    checkpoint=tmp_path/"model.bin"
    checkpoint.write_bytes(b"approved weights")
    registry=VerifiedModelRegistry()
    record=registry.register(manifest(checkpoint),checkpoint,Engine())
    assert record.manifest.model_id=="demo"
    assert registry.resolve("demo",TaskType.TEXT_TO_IMAGE).info.model_id=="demo"

def test_checksum_mismatch_fails_closed(tmp_path):
    checkpoint=tmp_path/"model.bin"
    checkpoint.write_bytes(b"tampered")
    m=ModelManifest("demo","1",(TaskType.TEXT_TO_IMAGE,),LICENSE,LICENSE,checkpoint_sha256="0"*64)
    with pytest.raises(PermissionError):
        VerifiedModelRegistry().register(m,checkpoint,Engine())

def test_unreviewed_license_blocks_registration(tmp_path):
    checkpoint=tmp_path/"model.bin"
    checkpoint.write_bytes(b"weights")
    bad=ComponentLicense("unknown","1","unknown","https://example.invalid","weights",False,False)
    m=ModelManifest("demo","1",(TaskType.TEXT_TO_IMAGE,),bad,bad,checkpoint_sha256=hashlib.sha256(b"weights").hexdigest())
    with pytest.raises(PermissionError):
        VerifiedModelRegistry().register(m,checkpoint,Engine())

def test_disabled_model_cannot_resolve(tmp_path):
    checkpoint=tmp_path/"model.bin"
    checkpoint.write_bytes(b"weights")
    registry=VerifiedModelRegistry()
    registry.register(manifest(checkpoint),checkpoint,Engine(),enabled=False)
    with pytest.raises(PermissionError):
        registry.resolve("demo",TaskType.TEXT_TO_IMAGE)
