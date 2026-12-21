"""Governed native text-to-video engine over the shared 24K latent space."""
from __future__ import annotations

from hashlib import sha256
import os
import tempfile

import torch
from typing import Any, Mapping, Protocol
from inspect import signature

from ..conditioning.video_references import VideoConditioningResolver
from ..contracts import (
    EngineCapabilities, GenerationRequest, GenerationResult, ModelInfo, Modality,
    QualityDimension, QualityReport, TaskType,
)
from ..video.timeline import FrameSignal, TemporalPolicy, evaluate_timeline


class VideoPromptTokenizer(Protocol):
    def encode(self, prompts: list[str]) -> tuple[Any, Any]: ...


class VideoTemporalEvaluator(Protocol):
    """Return measured frame metrics from an already decoded clip."""
    def evaluate(self, frames: Any) -> list[FrameSignal]: ...


class VideoArtifactStore(Protocol):
    def put(
        self, *, tenant_id: str, content: bytes, media_type: str,
        metadata: Mapping[str, str],
    ) -> str: ...


class NativeVideoEngine:
    """Adapt NativeVideoGenerator; checkpoints/tokenizer/storage are deployment supplied."""

    def __init__(
        self,
        *,
        model: Any,
        tokenizer: VideoPromptTokenizer,
        info: ModelInfo,
        artifact_store: VideoArtifactStore,
        conditioning_resolver: VideoConditioningResolver | None = None,
        temporal_evaluator: VideoTemporalEvaluator | None = None,
        temporal_policy: TemporalPolicy | None = None,
        require_temporal_evaluation: bool = True,
        max_frames: int = 128,
        max_pixels: int = 4_194_304,
        max_total_frame_pixels: int = 67_108_864,
        max_encoded_bytes: int = 512 * 1024 * 1024,
        max_steps: int = 100,
    ) -> None:
        if not callable(getattr(model, "generate", None)):
            raise TypeError("model must provide generate()")
        if not callable(getattr(tokenizer, "encode", None)):
            raise TypeError("tokenizer must provide encode()")
        if not isinstance(info, ModelInfo) or info.modality is not Modality.VIDEO:
            raise TypeError("a video ModelInfo manifest is required")
        if not callable(getattr(artifact_store, "put", None)):
            raise TypeError("artifact_store must provide put()")
        limits = (max_frames, max_pixels, max_total_frame_pixels, max_encoded_bytes, max_steps)
        if any(type(value) is not int or value < 1 for value in limits):
            raise ValueError("video generation limits must be positive integers")
        if (max_frames > 128 or max_pixels > 4_194_304
                or max_total_frame_pixels > 67_108_864
                or max_encoded_bytes > 512 * 1024 * 1024 or max_steps > 100):
            raise ValueError("video generation limits exceed the native engine hard ceilings")
        if max_total_frame_pixels < max_pixels:
            raise ValueError("total frame-pixel budget must allow at least one maximum-size frame")
        self.model = model
        self.tokenizer = tokenizer
        self._info = info
        self.artifact_store = artifact_store
        self.conditioning_resolver = conditioning_resolver
        if type(require_temporal_evaluation) is not bool:
            raise TypeError("require_temporal_evaluation must be boolean")
        self.temporal_evaluator = temporal_evaluator
        self.require_temporal_evaluation = require_temporal_evaluation
        self.temporal_policy = temporal_policy or TemporalPolicy()
        self.max_frames = max_frames
        self.max_pixels = max_pixels
        self.max_total_frame_pixels = max_total_frame_pixels
        self.max_encoded_bytes = max_encoded_bytes
        self.max_steps = max_steps
        self._capabilities = EngineCapabilities(
            implementation_id="core24k.native-video.v1",
            modality=Modality.VIDEO,
            tasks=(TaskType.TEXT_TO_VIDEO,),
        )
        if TaskType.TEXT_TO_VIDEO not in info.tasks:
            raise ValueError("video model manifest must declare text_to_video")

    @property
    def info(self) -> ModelInfo:
        return self._info

    @property
    def capabilities(self) -> EngineCapabilities:
        return self._capabilities

    def supports(self, task: TaskType) -> bool:
        return task in self._capabilities.tasks

    @staticmethod
    def _encode_mp4(
        frames: Any, *, fps: int, max_encoded_bytes: int,
    ) -> bytes:
        if type(fps) is not int or not 1 <= fps <= 60:
            raise ValueError("fps must be an integer between 1 and 60")
        if type(max_encoded_bytes) is not int or max_encoded_bytes < 1:
            raise ValueError("encoded video byte limit must be a positive integer")
        try:
            import numpy as np
            import imageio.v2 as imageio
        except ImportError as exc:
            raise RuntimeError("video encoding requires numpy and imageio with ffmpeg") from exc
        if not callable(getattr(frames, "detach", None)) or len(getattr(frames, "shape", ())) != 4:
            raise ValueError("decoded video must be a tensor with shape [T,3,H,W]")
        frame_count, channels, height, width = (int(value) for value in frames.shape)
        if channels != 3 or frame_count < 2 or height < 2 or width < 2:
            raise ValueError("decoded video must contain at least two RGB frames")
        if height % 2 or width % 2:
            raise ValueError("MP4 yuv420p encoding requires even frame width and height")
        path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as handle:
                path = handle.name
            with imageio.get_writer(
                path, format="FFMPEG", mode="I", fps=fps, codec="libx264",
                pixelformat="yuv420p", macro_block_size=1,
            ) as writer:
                # Convert and release one frame at a time. Materializing the
                # complete float clip and a second uint8 clip would multiply peak
                # host RAM by several times for long/high-resolution generations.
                for index in range(frame_count):
                    values = frames[index].detach().to(
                        device="cpu", dtype=__import__("torch").float32,
                    ).numpy()
                    if values.shape != (3, height, width) or not np.isfinite(values).all():
                        raise ValueError("decoded video contains an invalid or non-finite RGB frame")
                    frame = np.rint(
                        np.clip(np.transpose(values, (1, 2, 0)), 0.0, 1.0) * 255.0
                    ).astype(np.uint8)
                    writer.append_data(frame)
                    del frame, values
                    if os.path.getsize(path) > max_encoded_bytes:
                        raise ValueError("encoded video exceeds the configured artifact size limit")
            encoded_size = os.path.getsize(path)
            if encoded_size < 1 or encoded_size > max_encoded_bytes:
                raise ValueError("encoded video has an invalid or excessive artifact size")
            with open(path, "rb") as handle:
                content = handle.read(max_encoded_bytes + 1)
            if len(content) != encoded_size:
                raise RuntimeError("encoded video changed while being read")
            return content
        except ValueError:
            raise
        except Exception as exc:
            raise RuntimeError("MP4 encoding failed; verify the approved ffmpeg runtime") from exc
        finally:
            if path and os.path.exists(path):
                os.unlink(path)

    def generate(self, request: GenerationRequest, *, tenant_id: str | None = None, principal_context: Any | None = None) -> GenerationResult:
        request.validate()
        if not self.supports(request.task):
            raise ValueError(f"video engine does not support task: {request.task.value}")
        if getattr(self.model, "generation_ready", True) is not True:
            raise RuntimeError("native video engine is unavailable until an approved trained checkpoint is loaded")
        if self.require_temporal_evaluation and self.temporal_evaluator is None:
            raise RuntimeError("native video generation requires configured per-frame temporal and identity evaluation")
        if not isinstance(tenant_id, str) or not tenant_id.strip() or len(tenant_id) > 256:
            raise PermissionError("authenticated bounded tenant scope is required for video artifacts")
        frames = request.frames
        fps = request.fps
        if type(frames) is not int or frames < 2 or frames > self.max_frames:
            raise ValueError(f"frames must be an integer between 2 and {self.max_frames}")
        if type(fps) is not int or fps < 1 or fps > 60:
            raise ValueError("fps must be an integer between 1 and 60")
        if type(request.width) is not int or type(request.height) is not int:
            raise ValueError("video width and height must be integers")
        if request.width % 2 or request.height % 2:
            raise ValueError("MP4 yuv420p encoding requires even frame width and height")
        frame_pixels = request.width * request.height
        if frame_pixels > self.max_pixels:
            raise ValueError("requested video exceeds configured per-frame pixel limit")
        if frames * frame_pixels > self.max_total_frame_pixels:
            raise ValueError("requested video exceeds configured total frame-pixel budget")
        steps = request.parameters.get("steps", 30)
        if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= self.max_steps:
            raise ValueError(f"steps must be an integer in [1, {self.max_steps}]")
        if request.negative_prompt.strip():
            raise ValueError("negative prompts are not supported by this native text-encoder contract")
        if (request.face_reference_id or request.pose_reference_id or request.pose_sequence_reference_id or request.character_id) and self.conditioning_resolver is None:
            raise RuntimeError("video identity/pose references require a conditioning resolver")
        conditioning = (
            self.conditioning_resolver.resolve(request, tenant_id=tenant_id, frames=frames, principal_context=principal_context)
            if self.conditioning_resolver is not None
            else None
        )
        input_ids, attention_mask = self.tokenizer.encode([request.prompt])
        if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] < 1:
            raise ValueError("tokenizer must return non-empty input_ids with shape [1, sequence]")
        if not input_ids.dtype in (torch.int32, torch.int64):
            raise ValueError("tokenizer input_ids must use an integer tensor dtype")
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("tokenizer must return input_ids with shape [1, sequence]")
        if attention_mask is not None and (not isinstance(attention_mask, torch.Tensor) or attention_mask.shape != input_ids.shape):
            raise ValueError("tokenizer attention mask must be a tensor matching input_ids")
        parameter = next(self.model.parameters(), None)
        if parameter is None:
            raise RuntimeError("native video model has no parameters")
        generator = torch.Generator(device=parameter.device)
        generator.manual_seed(0 if request.seed is None else request.seed)
        self.model.eval()
        with torch.inference_mode():
            output = self.model.generate(
                input_ids,
                attention_mask=attention_mask,
                frames=frames,
                height=request.height,
                width=request.width,
                steps=steps,
                generator=generator,
                identity_features=(
                    conditioning.identity_features if conditioning is not None else None
                ),
                pose_keypoints=(
                    conditioning.pose_keypoints if conditioning is not None else None
                ),
            )
        expected_shape = (1, frames, 3, request.height, request.width)
        if not isinstance(output, torch.Tensor) or tuple(output.shape) != expected_shape:
            raise RuntimeError(
                "native video model returned an invalid frame batch or spatial resolution"
            )
        if not bool(torch.isfinite(output).all()):
            raise RuntimeError("native video model returned non-finite frame values")
        if bool((output < 0).any()) or bool((output > 1).any()):
            raise RuntimeError("native video model returned frames outside the normalized RGB range [0,1]")
        quality = None
        temporal_metadata = {"status": "not_configured"}
        temporal_evaluator = self.temporal_evaluator
        if temporal_evaluator is not None and callable(getattr(temporal_evaluator, "for_request", None)):
            temporal_evaluator = temporal_evaluator.for_request(
                request, tenant_id=tenant_id, principal_context=principal_context,
            )
        if temporal_evaluator is not None:
            signals = temporal_evaluator.evaluate(output[0])
            if not isinstance(signals, list) or not all(
                isinstance(signal, FrameSignal) for signal in signals
            ):
                raise TypeError("temporal evaluator must return a list of FrameSignal values")
            if len(signals) != frames or {signal.index for signal in signals} != set(range(frames)):
                raise ValueError("temporal evaluator must return exactly one signal for every frame")
            report = evaluate_timeline(signals, policy=self.temporal_policy)
            dimensions = []
            if signals:
                dimensions.extend((
                    QualityDimension(
                        name="identity_continuity",
                        score=sum(x.identity_score for x in signals) / len(signals),
                        passed=not report.identity_drift_frames,
                        details=f"drift frames: {report.identity_drift_frames}",
                    ),
                    QualityDimension(
                        name="body_geometry",
                        score=sum(x.body_score for x in signals) / len(signals),
                        passed=not report.anatomy_drift_frames and not report.geometry_drift_frames,
                        details=f"anatomy drift: {report.anatomy_drift_frames}; geometry drift: {report.geometry_drift_frames}",
                    ),
                ))
                clothing_values = [x.clothing_score for x in signals if x.clothing_score is not None]
                motion_values = [x.motion_smoothness for x in signals if x.motion_smoothness is not None]
                if clothing_values:
                    dimensions.append(QualityDimension(
                        name="clothing_continuity",
                        score=sum(clothing_values) / len(clothing_values),
                        passed=not report.clothing_drift_frames,
                        details=f"drift frames: {report.clothing_drift_frames}",
                    ))
                if motion_values:
                    dimensions.append(QualityDimension(
                        name="motion_smoothness",
                        score=sum(motion_values) / len(motion_values),
                        passed=not report.motion_drift_frames,
                        details=f"drift frames: {report.motion_drift_frames}",
                    ))
            quality = QualityReport(
                dimensions=tuple(dimensions),
                hard_failures=report.failures,
            )
            temporal_metadata = {
                "status": "accepted" if report.accepted else "rejected",
                "failures": list(report.failures),
                "identity_drift_frames": list(report.identity_drift_frames),
                "anatomy_drift_frames": list(report.anatomy_drift_frames),
                "clothing_drift_frames": list(report.clothing_drift_frames),
                "motion_drift_frames": list(report.motion_drift_frames),
                "geometry_drift_frames": list(report.geometry_drift_frames),
                "mean_pose_delta": report.mean_pose_delta,
                "mean_landmark_jitter": report.mean_landmark_jitter,
            }
            if not report.accepted:
                return GenerationResult(
                    request_id="rejected-" + str(request.seed or 0),
                    model_id=self.info.model_id,
                    status="rejected",
                    metadata={"temporal_quality": temporal_metadata},
                    quality=quality,
                )
        encoded = self._encode_mp4(
            output[0], fps=fps, max_encoded_bytes=self.max_encoded_bytes,
        )
        digest = sha256(encoded).hexdigest()
        store_kwargs = {}
        if "principal_context" in signature(self.artifact_store.put).parameters:
            store_kwargs["principal_context"] = principal_context
        artifact_uri = self.artifact_store.put(
            tenant_id=tenant_id,
            content=encoded,
            media_type="video/mp4",
            metadata={
                "profile_id": str(request.parameters.get("profile_id", "")),
                "model_id": self.info.model_id,
                "model_version": self.info.version,
                "task": request.task.value,
                "sha256": digest,
                "frames": str(frames),
                "fps": str(fps),
                "width": str(request.width),
                "height": str(request.height),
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
            quality=quality,
            metadata={
                "media_type": "video/mp4",
                "sha256": digest,
                "frames": frames,
                "fps": fps,
                "duration_seconds": round(frames / fps, 3),
                "width": request.width,
                "height": request.height,
                "steps": steps,
                "seed": request.seed,
                "identity_reference_supplied": bool(request.face_reference_id or request.character_id),
                "character_id": request.character_id,
                "identity_profile_version": request.identity_profile_version,
                "pose_reference_supplied": bool(request.pose_reference_id),
                "pose_sequence_reference_supplied": bool(request.pose_sequence_reference_id),
                "pose_conditioning_mode": (
                    conditioning.pose_mode if conditioning is not None else "none"
                ),
                "temporal_quality": temporal_metadata,
            },
        )
