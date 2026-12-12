"""Concrete adapters that expose loaded model pipelines through the Engine contract.

Adapters do not download checkpoints. The deployment supplies compatible,
already-loaded pipelines, authorized reference resolvers and private asset sinks.
"""
from __future__ import annotations
import re
from typing import Any, Callable, Mapping, Protocol
from core24k.contracts import Engine, EngineCapabilities, GenerationRequest, GenerationResult, ModelInfo, Modality, TaskType

class ImageAssetSink(Protocol):
    def store_generated_image(self, image: Any, request: GenerationRequest, model_id: str) -> str: ...

class EditReferenceResolver(Protocol):
    def resolve_edit_inputs(self, request: GenerationRequest) -> Mapping[str, Any]: ...

class VisualReferenceResolver(Protocol):
    def resolve_visual_inputs(self, request: GenerationRequest) -> Mapping[str, Any]: ...

class FlowDiTImageEngine:
    """Engine adapter for the native 24K Flow-DiT image pipeline."""
    _ALLOWED_EDIT_INPUTS = {
        "source_images", "edit_mask", "visual_contexts", "visual_masks", "visual_inputs",
    }
    _ALLOWED_VISUAL_INPUTS = {"visual_contexts", "visual_masks", "visual_inputs"}

    def __init__(
        self,
        info: ModelInfo,
        pipeline: Any,
        asset_sink: ImageAssetSink,
        *,
        edit_resolver: EditReferenceResolver | None = None,
        visual_reference_resolver: VisualReferenceResolver | None = None,
    ) -> None:
        if info.modality.value != "image":
            raise ValueError("FlowDiT image adapter requires image modality")
        supported = {TaskType.TEXT_TO_IMAGE, TaskType.IMAGE_EDIT}
        if not info.tasks or not set(info.tasks).issubset(supported):
            raise ValueError("FlowDiT image adapter only supports text-to-image and image-edit")
        if not callable(getattr(pipeline, "generate", None)):
            raise TypeError("pipeline must expose generate()")
        if not callable(getattr(asset_sink, "store_generated_image", None)):
            raise TypeError("asset sink must expose store_generated_image()")
        if TaskType.IMAGE_EDIT in info.tasks and edit_resolver is None:
            raise ValueError("image-edit task requires an authorized edit reference resolver")
        self._info = info
        self.pipeline = pipeline
        self.asset_sink = asset_sink
        self.edit_resolver = edit_resolver
        self.visual_reference_resolver = visual_reference_resolver

    @property
    def info(self) -> ModelInfo:
        return self._info

    @property
    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities("24k-flow-dit-image", Modality.IMAGE, tuple(self._info.tasks))

    def supports(self, task: TaskType) -> bool:
        return task in self.capabilities.tasks

    def generate(self, request: GenerationRequest) -> GenerationResult:
        request.validate()
        if not self.supports(request.task):
            raise ValueError("engine does not support requested task")
        if request.negative_prompt.strip():
            raise ValueError("native FlowDiT pipeline does not implement negative-prompt conditioning")
        kwargs: dict[str, Any] = {}
        has_typed_visual_refs = bool(request.pose_reference_id or request.face_reference_id)
        if request.task is TaskType.IMAGE_EDIT:
            if not request.reference_ids:
                raise ValueError("image-edit requires at least one authorized source reference")
            if self.edit_resolver is None:
                raise RuntimeError("edit resolver is unavailable")
            resolved = dict(self.edit_resolver.resolve_edit_inputs(request))
            if set(resolved) - self._ALLOWED_EDIT_INPUTS:
                raise ValueError("edit resolver returned unsupported pipeline inputs")
            if "source_images" not in resolved or "edit_mask" not in resolved:
                raise ValueError("edit resolver must provide source_images and edit_mask")
            kwargs.update(resolved)
            if has_typed_visual_refs:
                if self.visual_reference_resolver is None:
                    raise ValueError("image references require an authorized visual reference resolver")
                visual = dict(self.visual_reference_resolver.resolve_visual_inputs(request))
                if not visual or set(visual) - self._ALLOWED_VISUAL_INPUTS:
                    raise ValueError("visual reference resolver returned invalid inputs")
                kwargs.update(visual)
        elif request.reference_ids or has_typed_visual_refs:
            if self.visual_reference_resolver is None:
                raise ValueError("image references require an authorized visual reference resolver")
            visual = dict(self.visual_reference_resolver.resolve_visual_inputs(request))
            if not visual or set(visual) - self._ALLOWED_VISUAL_INPUTS:
                raise ValueError("visual reference resolver returned invalid inputs")
            kwargs.update(visual)
        steps = request.parameters.get("steps", 30)
        if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= 200:
            raise ValueError("steps must be an integer between 1 and 200")
        result = self.pipeline.generate(
            [request.prompt], height=request.height, width=request.width,
            steps=steps, seed=request.seed if request.seed is not None else 0,
            **kwargs,
        )
        if getattr(result, "images", None) is None or len(result.images) != 1:
            raise RuntimeError("image pipeline must return exactly one image")
        asset_id = self.asset_sink.store_generated_image(result.images[0], request, self.info.model_id)
        if not isinstance(asset_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{8,200}", asset_id):
            raise RuntimeError("asset sink must return an opaque private asset identifier")
        return GenerationResult(
            request_id=f"24k-{asset_id[:24]}",
            model_id=self.info.model_id,
            status="succeeded",
            artifacts=(asset_id,),
            metadata={
                "width": request.width,
                "height": request.height,
                "task": request.task.value,
                "pipeline": "flow_dit_image",
            },
        )

class EngineAdapterFactory:
    """Explicit architecture-to-adapter registry; no dynamic imports or downloads."""
    def __init__(self) -> None:
        self._builders: dict[str, Callable[..., Engine]] = {}

    def register(self, architecture_id: str, builder: Callable[..., Engine]) -> None:
        key = architecture_id.strip().lower()
        if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]{1,63}", key):
            raise ValueError("invalid architecture_id")
        if key in self._builders:
            raise ValueError("architecture adapter is already registered")
        if not callable(builder):
            raise TypeError("adapter builder must be callable")
        self._builders[key] = builder

    def build(self, architecture_id: str, **components: Any) -> Engine:
        key = architecture_id.strip().lower()
        builder = self._builders.get(key)
        if builder is None:
            raise LookupError("architecture adapter is not installed")
        engine = builder(**components)
        if not callable(getattr(engine, "generate", None)) or not callable(getattr(engine, "supports", None)):
            raise TypeError("adapter builder did not return an Engine-compatible object")
        info = engine.info
        if not isinstance(info, ModelInfo):
            raise TypeError("adapter engine info must be ModelInfo")
        return engine

    def register_native_flow_dit(self) -> None:
        """Install the reviewed native image adapter builder."""
        def build_native(
            *,
            info: ModelInfo,
            model: Any,
            autoencoder: Any,
            text_encoder: Any,
            compatibility: Any,
            asset_sink: ImageAssetSink,
            edit_resolver: EditReferenceResolver | None = None,
            visual_reference_resolver: VisualReferenceResolver | None = None,
        ) -> Engine:
            from core24k.pipeline.image import ImageGenerationPipeline

            pipeline = ImageGenerationPipeline(
                model, autoencoder, text_encoder, compatibility
            )
            return FlowDiTImageEngine(
                info, pipeline, asset_sink, edit_resolver=edit_resolver,
                visual_reference_resolver=visual_reference_resolver,
            )

        self.register("24k-flow-dit", build_native)

    def register_verified_flow_dit(
        self,
        registry: Any,
        manifest: Any,
        checkpoint_path: str,
        *,
        info: ModelInfo,
        model: Any,
        autoencoder: Any,
        text_encoder: Any,
        compatibility: Any,
        asset_sink: ImageAssetSink,
        edit_resolver: EditReferenceResolver | None = None,
        visual_reference_resolver: VisualReferenceResolver | None = None,
        loader: Any = None,
        enabled: bool = True,
    ) -> tuple[Any, Any]:
        """Verify and load a native stack, build its adapter, then register it."""
        from core24k.pipeline.compatibility import validate_image_stack
        from core24k.registry.checkpoints import VerifiedCheckpointLoader
        from core24k.registry.models import validate_engine_pipeline_binding

        if compatibility.architecture_id != "24k-flow-dit":
            raise ValueError("native registration requires the 24k-flow-dit architecture")
        if compatibility.model_id != manifest.model_id:
            raise ValueError("compatibility model identity does not match manifest")
        if compatibility.model_version != manifest.version:
            raise ValueError("compatibility model version does not match manifest")
        if compatibility.checkpoint_sha256.lower() != manifest.checkpoint_sha256.lower():
            raise ValueError("compatibility checksum does not match manifest")
        report = (loader or VerifiedCheckpointLoader()).load_flow_dit(
            checkpoint_path, model=model, manifest=manifest
        )
        validate_image_stack(model, autoencoder, text_encoder, compatibility)
        engine = self.build(
            compatibility.architecture_id,
            info=info,
            model=model,
            autoencoder=autoencoder,
            text_encoder=text_encoder,
            compatibility=compatibility,
            asset_sink=asset_sink,
            edit_resolver=edit_resolver,
            visual_reference_resolver=visual_reference_resolver,
        )
        validate_engine_pipeline_binding(
            engine,
            model=model,
            autoencoder=autoencoder,
            text_encoder=text_encoder,
            compatibility=compatibility,
        )
        registered = registry.register(
            manifest, checkpoint_path, engine, enabled=enabled
        )
        return registered, report


class VideoAssetSink(Protocol):
    def store_generated_video(self, video: Any, request: GenerationRequest, model_id: str) -> str: ...

class VideoReferenceResolver(Protocol):
    def resolve_video_inputs(self, request: GenerationRequest) -> Mapping[str, Any]: ...

class PipelineVideoEngine:
    """Adapter for an already-loaded text-to-video or image-to-video pipeline."""
    _ALLOWED_INPUTS = {"reference_images", "conditioning"}

    def __init__(
        self,
        info: ModelInfo,
        pipeline: Any,
        asset_sink: VideoAssetSink,
        *,
        reference_resolver: VideoReferenceResolver | None = None,
    ) -> None:
        if info.modality.value != "video":
            raise ValueError("video adapter requires video modality")
        supported = {TaskType.TEXT_TO_VIDEO, TaskType.IMAGE_TO_VIDEO}
        if not info.tasks or not set(info.tasks).issubset(supported):
            raise ValueError("video adapter only supports text-to-video and image-to-video")
        if not callable(getattr(pipeline, "generate", None)):
            raise TypeError("video pipeline must expose generate()")
        if not callable(getattr(asset_sink, "store_generated_video", None)):
            raise TypeError("video asset sink must expose store_generated_video()")
        if TaskType.IMAGE_TO_VIDEO in info.tasks and reference_resolver is None:
            raise ValueError("image-to-video requires an authorized reference resolver")
        self._info = info
        self.pipeline = pipeline
        self.asset_sink = asset_sink
        self.reference_resolver = reference_resolver

    @property
    def info(self) -> ModelInfo:
        return self._info

    @property
    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities("pipeline-video", Modality.VIDEO, tuple(self._info.tasks))

    def supports(self, task: TaskType) -> bool:
        return task in self.capabilities.tasks

    def generate(self, request: GenerationRequest) -> GenerationResult:
        request.validate()
        if not self.supports(request.task):
            raise ValueError("video engine does not support requested task")
        kwargs: dict[str, Any] = {}
        has_references = bool(
            request.reference_ids or request.pose_reference_id or request.face_reference_id
        )
        if request.task is TaskType.IMAGE_TO_VIDEO:
            if not has_references or self.reference_resolver is None:
                raise ValueError("image-to-video requires at least one authorized reference")
            resolved = dict(self.reference_resolver.resolve_video_inputs(request))
            if (
                not resolved
                or set(resolved) - self._ALLOWED_INPUTS
                or "reference_images" not in resolved
                or not resolved["reference_images"]
            ):
                raise ValueError("video reference resolver returned invalid inputs")
            kwargs.update(resolved)
        elif has_references:
            raise ValueError("text-to-video does not accept image, face or pose references")
        video = self.pipeline.generate(
            request.prompt, width=request.width, height=request.height,
            frames=request.frames, fps=request.fps, seed=request.seed, **kwargs,
        )
        asset_id = self.asset_sink.store_generated_video(video, request, self.info.model_id)
        if not isinstance(asset_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{8,200}", asset_id):
            raise RuntimeError("video asset sink must return an opaque private asset identifier")
        return GenerationResult(
            request_id=f"24k-{asset_id[:24]}",
            model_id=self.info.model_id,
            status="succeeded",
            artifacts=(asset_id,),
            metadata={
                "width": request.width, "height": request.height,
                "frames": request.frames, "fps": request.fps,
                "task": request.task.value, "pipeline": "video",
            },
        )
