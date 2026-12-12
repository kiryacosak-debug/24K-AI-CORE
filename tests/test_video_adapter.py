from types import SimpleNamespace
import pytest
from core24k.contracts import ComponentLicense, GenerationRequest, ModelInfo, Modality, TaskType
from core24k.inference.adapters import PipelineVideoEngine

LIC=ComponentLicense("video-demo","1","Apache-2.0","https://example.invalid","weights",True,True)
def info(tasks):
    return ModelInfo("video-demo","1",tasks,Modality.VIDEO,LIC,LIC,enabled=True)
class Pipeline:
    def __init__(self): self.calls=[]
    def generate(self,prompt,**kwargs):
        self.calls.append((prompt,kwargs))
        return b"video-data"
class Sink:
    def store_generated_video(self,video,request,model_id):
        assert video==b"video-data"
        return "video_asset_12345"
class Resolver:
    def resolve_video_inputs(self,request):
        return {"reference_images":["decoded-private-image"]}

def test_text_to_video_pipeline_adapter():
    pipeline=Pipeline()
    engine=PipelineVideoEngine(info((TaskType.TEXT_TO_VIDEO,)),pipeline,Sink())
    request=GenerationRequest(TaskType.TEXT_TO_VIDEO,"a moving scene",frames=48,fps=24)
    result=engine.generate(request)
    assert result.artifacts==("video_asset_12345",)
    assert pipeline.calls[0][1]["frames"]==48

def test_image_to_video_requires_authorized_reference_resolver():
    with pytest.raises(ValueError):
        PipelineVideoEngine(info((TaskType.IMAGE_TO_VIDEO,)),Pipeline(),Sink())
    pipeline=Pipeline()
    engine=PipelineVideoEngine(info((TaskType.IMAGE_TO_VIDEO,)),pipeline,Sink(),reference_resolver=Resolver())
    request=GenerationRequest(TaskType.IMAGE_TO_VIDEO,"animate",reference_ids=("asset_ref123",),frames=24,fps=24)
    assert engine.generate(request).status=="succeeded"

def test_video_rejects_non_private_output_reference():
    class BadSink:
        def store_generated_video(self,video,request,model_id):
            return "https://provider.invalid/video.mp4"
    engine=PipelineVideoEngine(info((TaskType.TEXT_TO_VIDEO,)),Pipeline(),BadSink())
    with pytest.raises(RuntimeError):
        engine.generate(GenerationRequest(TaskType.TEXT_TO_VIDEO,"scene",frames=24,fps=24))
