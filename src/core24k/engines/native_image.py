"""Native Flow-DiT engine adapter: governed request -> conditioning -> artifact."""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from io import BytesIO
from typing import Any, Mapping, Protocol, Sequence
from inspect import signature

from ..contracts import (
    EngineCapabilities, GenerationRequest, GenerationResult, ModelInfo, Modality, TaskType,
)


class ImageArtifactStore(Protocol):
    """Tenant-scoped durable artifact storage supplied by the deployment."""
    def put(
        self, *, tenant_id: str, content: bytes, media_type: str,
        metadata: Mapping[str, str],
    ) -> str: ...


@dataclass(frozen=True)
class ImageConditioning:
    """Pre-resolved model tensors; face and pose references remain separate."""
    visual_inputs: Mapping[str, Any] = field(default_factory=dict)
    visual_contexts: Mapping[str, Any] = field(default_factory=dict)
    visual_masks: Mapping[str, Any] = field(default_factory=dict)
    source_images: Any | None = None
    edit_mask: Any | None = None


class ImageConditioningResolver(Protocol):
    def resolve(self, request: GenerationRequest, *, tenant_id: str, principal_context: Any | None = None) -> ImageConditioning: ...


class NativeFlowImageEngine:
    """Adapt a compatibility-checked ImageGenerationPipeline to the engine contract.

    No checkpoint, VAE, tokenizer, external model, or artifact store is loaded
    implicitly. The deployment supplies each approved dependency.
    """

    def __init__(
        self,
        *,
        pipeline: Any,
        info: ModelInfo,
        artifact_store: ImageArtifactStore,
        conditioning_resolver: ImageConditioningResolver | None = None,
        body_geometry_evaluator: Any | None = None,
        max_pixels: int = 16_777_216,
        max_encoded_bytes: int = 128 * 1024 * 1024,
        max_steps: int = 100,
    ) -> None:
        if not callable(getattr(pipeline, "generate", None)):
            raise TypeError("pipeline must provide generate()")
        if not isinstance(info, ModelInfo) or info.modality is not Modality.IMAGE:
            raise TypeError("an image ModelInfo manifest is required")
        if not callable(getattr(artifact_store, "put", None)):
            raise TypeError("artifact_store must provide put()")
        limits = (max_pixels, max_encoded_bytes, max_steps)
        if any(type(value) is not int or value < 1 for value in limits):
            raise ValueError("image engine limits must be positive integers")
        if max_pixels > 16_777_216 or max_encoded_bytes > 128 * 1024 * 1024 or max_steps > 100:
            raise ValueError("image engine limits exceed absolute safety ceilings")
        self.pipeline = pipeline
        self._info = info
        self.artifact_store = artifact_store
        self.conditioning_resolver = conditioning_resolver
        if body_geometry_evaluator is not None and not any(
            callable(getattr(body_geometry_evaluator, name, None))
            for name in ("evaluate", "for_request")
        ):
            raise TypeError("body_geometry_evaluator must provide evaluate() or for_request()")
        self.body_geometry_evaluator = body_geometry_evaluator
        self.max_pixels = max_pixels
        self.max_encoded_bytes = max_encoded_bytes
        self.max_steps = max_steps
        self._capabilities = EngineCapabilities(
            implementation_id="core24k.native-flow-image.v1",
            modality=Modality.IMAGE,
            tasks=tuple(task for task in info.tasks if task in (
                TaskType.TEXT_TO_IMAGE, TaskType.IMAGE_EDIT,
            )),
        )
        if not self._capabilities.tasks:
            raise ValueError("image manifest must declare text-to-image or image-edit")

    @property
    def info(self) -> ModelInfo:
        return self._info

    @property
    def capabilities(self) -> EngineCapabilities:
        return self._capabilities

    def supports(self, task: TaskType) -> bool:
        return task in self._capabilities.tasks

    @staticmethod
    def _encode_png(
        image: Any, *, input_range: str, max_encoded_bytes: int,
    ) -> bytes:
        if type(max_encoded_bytes) is not int or max_encoded_bytes < 1:
            raise ValueError("encoded image byte limit must be a positive integer")
        try:
            import numpy as np
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError("install the image runtime dependencies: numpy and Pillow") from exc
        values = image.detach().to(device="cpu", dtype=__import__("torch").float32).numpy()
        if values.ndim != 3 or values.shape[0] != 3:
            raise ValueError("decoded image must have shape [3,H,W]")
        if not np.isfinite(values).all():
            raise ValueError("decoded image contains non-finite values")
        if input_range == "minus_one_to_one":
            # Normalize in place: avoid allocating a second float32 image.
            np.add(values, 1.0, out=values)
            np.multiply(values, 0.5, out=values)
        elif input_range != "zero_to_one":
            raise ValueError("unsupported VAE output range")
        # Keep the working float buffer bounded to one image and perform all
        # channel-wise arithmetic in place before the single uint8 conversion.
        np.clip(values, 0.0, 1.0, out=values)
        np.multiply(values, 255.0, out=values)
        np.rint(values, out=values)
        pixels = np.transpose(values, (1, 2, 0)).astype(np.uint8, copy=True)
        del values
        buffer = BytesIO()
        Image.fromarray(pixels, mode="RGB").save(buffer, format="PNG", optimize=True)
        del pixels
        if buffer.getbuffer().nbytes > max_encoded_bytes:
            raise ValueError("encoded image exceeds the configured artifact size limit")
        return buffer.getvalue()

    def generate(self, request: GenerationRequest, *, tenant_id: str | None = None, principal_context: Any | None = None) -> GenerationResult:
        request.validate()
        if not self.supports(request.task):
            raise ValueError(f"image engine does not support task: {request.task.value}")
        if not isinstance(tenant_id, str) or not tenant_id.strip() or len(tenant_id) > 256:
            raise PermissionError("bounded authenticated tenant scope is required for image artifacts")
        if principal_context is not None and principal_context.tenant.tenant_id != tenant_id:
            raise PermissionError("image generation tenant does not match verified principal context")
        if request.negative_prompt.strip():
            raise ValueError(
                "negative prompts are not supported by this native text-encoder contract"
            )
        if type(request.width) is not int or type(request.height) is not int:
            raise ValueError("image width and height must be integers")
        if request.width <= 0 or request.height <= 0 or request.width % 8 or request.height % 8:
            raise ValueError("image dimensions must be positive multiples of eight")
        if request.width * request.height > self.max_pixels:
            raise ValueError("requested image exceeds configured pixel limit")
        steps = request.parameters.get("steps", 30)
        if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= self.max_steps:
            raise ValueError(f"steps must be an integer in [1, {self.max_steps}]")
        conditioning = ImageConditioning()
        if self.conditioning_resolver is not None:
            conditioning = self.conditioning_resolver.resolve(request, tenant_id=tenant_id, principal_context=principal_context)
            if not isinstance(conditioning, ImageConditioning):
                raise TypeError("conditioning resolver must return ImageConditioning")
        elif request.reference_ids or request.face_reference_id or request.pose_reference_id or request.character_id:
            raise RuntimeError("reference conditioning was requested but no resolver is configured")
        if request.task is TaskType.IMAGE_EDIT and (
            conditioning.source_images is None or conditioning.edit_mask is None
        ):
            raise ValueError("image-edit requests require a source image and an explicit edit mask")
        result = self.pipeline.generate(
            [request.prompt],
            height=request.height,
            width=request.width,
            steps=steps,
            seed=0 if request.seed is None else request.seed,
            visual_inputs=dict(conditioning.visual_inputs) or None,
            visual_contexts=dict(conditioning.visual_contexts) or None,
            visual_masks=dict(conditioning.visual_masks) or None,
            source_images=conditioning.source_images,
            edit_mask=conditioning.edit_mask,
        )
        import torch
        if not isinstance(result.images, torch.Tensor):
            raise RuntimeError("native image pipeline must return a tensor batch")
        expected_shape = (1, 3, request.height, request.width)
        if tuple(result.images.shape) != expected_shape:
            raise RuntimeError(
                "native image pipeline returned an invalid batch or spatial resolution"
            )
        if not bool(torch.isfinite(result.images).all()):
            raise RuntimeError("native image pipeline returned non-finite pixel values")
        if bool((result.images < -1.001).any()) or bool((result.images > 1.001).any()):
            raise RuntimeError("native image pipeline returned pixels outside the supported VAE range")
        geometry_quality = None
        geometry_evaluator = self.body_geometry_evaluator
        if geometry_evaluator is not None and callable(getattr(geometry_evaluator, "for_request", None)):
            geometry_evaluator = geometry_evaluator.for_request(
                request, tenant_id=tenant_id, principal_context=principal_context,
            )
        if geometry_evaluator is not None:
            geometry_report = geometry_evaluator.evaluate(result.images[0])
            from ..contracts import QualityDimension, QualityReport
            if not all(hasattr(geometry_report, name) for name in (
                "accepted", "score", "max_relative_delta", "ratio_deltas", "identity",
            )):
                raise TypeError("body geometry evaluator returned an invalid report")
            geometry_quality = QualityReport(dimensions=(QualityDimension(
                name="canonical_profile_identity_and_geometry",
                score=float(geometry_report.score),
                passed=bool(geometry_report.accepted),
                details=(
                    f"maximum relative delta: {geometry_report.max_relative_delta:.6f}; "
                    f"ratio deltas: {dict(geometry_report.ratio_deltas)}; "
                    f"identity similarity: {geometry_report.identity.similarity:.6f}"
                ),
            ),))
            if not geometry_report.accepted:
                return GenerationResult(
                    request_id="rejected-" + str(request.seed or 0),
                    model_id=self.info.model_id,
                    status="rejected",
                    quality=geometry_quality,
                    metadata={
                        "quality_gate": "canonical_body_geometry",
                        "reason": getattr(geometry_report, "reason", None),
                        "artifact_stored": False,
                    },
                )
        encoded = self._encode_png(
            result.images[0],
            input_range=self.pipeline.autoencoder.spec.input_range,
            max_encoded_bytes=self.max_encoded_bytes,
        )
        digest = sha256(encoded).hexdigest()
        store_kwargs = {}
        if "principal_context" in signature(self.artifact_store.put).parameters:
            store_kwargs["principal_context"] = principal_context
        artifact_uri = self.artifact_store.put(
            tenant_id=tenant_id,
            content=encoded,
            media_type="image/png",
            metadata={
                "profile_id": str(request.parameters.get("profile_id", "")),
                "model_id": self.info.model_id,
                "model_version": self.info.version,
                "task": request.task.value,
                "sha256": digest,
                "vae_fingerprint": result.vae_fingerprint,
                "text_encoder_id": result.text_encoder_id,
                "text_encoder_revision": result.text_encoder_revision,
                "source_rights_verified": str(
                    request.parameters.get("source_rights_verified") is True
                ),
                "source_rights_provenance": str(
                    request.parameters.get("source_rights_provenance", "")
                ),
            },
            **store_kwargs,
        )
        if not isinstance(artifact_uri, str) or not artifact_uri.strip():
            raise RuntimeError("artifact store returned an invalid URI")
        return GenerationResult(
            request_id=digest[:32],
            model_id=self.info.model_id,
            status="completed",
            artifacts=(artifact_uri,),
            quality=geometry_quality,
            metadata={
                "media_type": "image/png",
                "sha256": digest,
                "width": request.width,
                "height": request.height,
                "seed": request.seed,
                "steps": steps,
                "identity_reference_supplied": bool(request.face_reference_id or request.character_id),
                "character_id": request.character_id,
                "identity_profile_version": request.identity_profile_version,
                "pose_reference_supplied": bool(request.pose_reference_id),
                "identity_and_pose_are_distinct_inputs": True,
                "body_geometry_quality": (
                    "accepted" if geometry_quality is not None else "not_configured"
                ),
                "source_rights_verified": (
                    request.parameters.get("source_rights_verified") is True
                    if request.task is TaskType.IMAGE_EDIT else None
                ),
                "source_rights_provenance": (
                    request.parameters.get("source_rights_provenance", "")
                    if request.task is TaskType.IMAGE_EDIT else None
                ),
            },
        )
