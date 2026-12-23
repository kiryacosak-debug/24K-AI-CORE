"""Native, checkpoint-gated inference backends for image and video jobs.

No remote provider fallback is used. A backend can only be constructed with
explicitly loaded 24K model weights whose training metadata is verified.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch
from torch import Tensor

from core24k.editing.private_asset_loader import PrivateAssetEditLoader
from core24k.jobs.engine import GenerationJob, JobOperation
from core24k.jobs.worker import BackendFailure, WorkerExecutionContext
from core24k.models.flow_dit import FlowDiT, sample_flow
from core24k.models.latent_autoencoder import NativeLatentAutoencoder
from core24k.models.video_flow_dit import VideoFlowDiT, sample_video_flow


class TextConditioner(Protocol):
    """Native text encoder adapter returning [1,tokens,dimension] and mask."""

    def encode(self, prompt: str, *, device: torch.device) -> tuple[Tensor, Tensor]: ...


class PrivateAssetStore(Protocol):
    """Private storage boundary; implementations must enforce tenant ownership."""

    def load_image(self, asset_ref: str, *, context: object) -> Tensor: ...
    def save_image(self, image: Tensor, *, profile_id: str, context: object) -> str: ...
    def save_video(self, frames: Tensor, *, fps: int, profile_id: str, context: object) -> str: ...

class NativeReferenceConditioner(Protocol):
    """Trained visual encoder for tenant-owned face, pose and image references."""

    def encode(
        self, asset_ref: str, role: str, *, assets: PrivateAssetStore,
        context: object, device: torch.device,
        character_id: str | None = None,
        identity_profile_version: int | None = None,
    ) -> tuple[Tensor, Tensor]: ...


@dataclass(frozen=True)
class TrainedModelProof:
    architecture_id: str
    architecture_revision: str
    training_steps: int
    checkpoint_digest: str

    def validate(self, *, architecture_id: str, architecture_revision: str) -> None:
        import re

        if self.architecture_id != architecture_id or self.architecture_revision != architecture_revision:
            raise ValueError("checkpoint architecture does not match the native model")
        if type(self.training_steps) is not int or self.training_steps < 1:
            raise ValueError("native inference requires a checkpoint with completed training steps")
        if not re.fullmatch(r"[a-f0-9]{64}", self.checkpoint_digest):
            raise ValueError("checkpoint digest must be a SHA-256 hex digest")


def _positive_int(payload: object, key: str, default: int, *, maximum: int) -> int:
    value = payload.get(key, default)  # type: ignore[union-attr]
    if type(value) is not int or not 1 <= value <= maximum:
        raise BackendFailure("invalid_" + key, retryable=False)
    return value


def _condition(
    conditioner: TextConditioner, prompt: str, device: torch.device,
    *, reference_conditioner: NativeReferenceConditioner | None = None,
    payload: object | None = None, assets: PrivateAssetStore | None = None,
    principal_context: object | None = None,
) -> tuple[Tensor, Tensor]:
    try:
        context, mask = conditioner.encode(prompt, device=device)
        if context.ndim != 3 or context.shape[0] != 1 or mask.shape != context.shape[:2]:
            raise ValueError("invalid native text conditioning shape")
        if not bool(mask.to(dtype=torch.bool).any(dim=1).all()) or not bool(torch.isfinite(context).all()):
            raise ValueError("invalid native text conditioning values")
        mask = mask.to(device=device, dtype=torch.bool)
        if payload is None:
            return context, mask
        references: list[tuple[str, str]] = []
        raw_ids = payload.get("reference_ids", ())  # type: ignore[union-attr]
        if not isinstance(raw_ids, (list, tuple)) or len(raw_ids) > 8:
            raise BackendFailure("invalid_reference_ids", retryable=False)
        references.extend((item, "reference") for item in raw_ids)
        for key, role in (("face_reference_id", "face"), ("pose_reference_id", "pose")):
            item = payload.get(key)  # type: ignore[union-attr]
            if item is not None:
                references.append((item, role))
        if not references:
            return context, mask
        if reference_conditioner is None or assets is None or principal_context is None:
            raise BackendFailure("reference_conditioner_unavailable", retryable=False)
        seen: set[str] = set()
        token_parts: list[Tensor] = [context]
        mask_parts: list[Tensor] = [mask]
        for asset_ref, role in references:
            if not isinstance(asset_ref, str) or not asset_ref or asset_ref in seen:
                raise BackendFailure("invalid_reference_ids", retryable=False)
            seen.add(asset_ref)
            ref_tokens, ref_mask = reference_conditioner.encode(
                asset_ref, role, assets=assets, context=principal_context, device=device,
                character_id=payload.get("character_id"),  # type: ignore[union-attr]
                identity_profile_version=payload.get("identity_profile_version"),  # type: ignore[union-attr]
            )
            if (
                ref_tokens.ndim != 3 or ref_tokens.shape[0] != 1
                or ref_tokens.shape[2] != context.shape[2]
                or ref_mask.shape != ref_tokens.shape[:2]
                or ref_tokens.shape[1] < 1 or ref_tokens.shape[1] > 256
                or not bool(torch.isfinite(ref_tokens).all())
            ):
                raise BackendFailure("invalid_reference_conditioning", retryable=False)
            token_parts.append(ref_tokens.to(device=device, dtype=context.dtype))
            mask_parts.append(ref_mask.to(device=device, dtype=torch.bool))
        merged_tokens = torch.cat(token_parts, dim=1)
        merged_mask = torch.cat(mask_parts, dim=1)
        if merged_tokens.shape[1] > 512 or not bool(merged_mask.any(dim=1).all()):
            raise BackendFailure("reference_context_limit_exceeded", retryable=False)
        return merged_tokens, merged_mask
    except BackendFailure:
        raise
    except Exception as exc:
        raise BackendFailure("text_conditioning_failed", retryable=False) from exc


class NativeImageBackend:
    """Flow-DiT + native KL autoencoder image backend; supports latent-space edits."""

    def __init__(
        self, *, model: FlowDiT, autoencoder: NativeLatentAutoencoder,
        conditioner: TextConditioner, assets: PrivateAssetStore,
        model_proof: TrainedModelProof, autoencoder_proof: TrainedModelProof,
        reference_conditioner: NativeReferenceConditioner | None = None,
        edit_asset_loader: PrivateAssetEditLoader | None = None,
        device: torch.device | None = None,
    ) -> None:
        model_proof.validate(
            architecture_id=model.architecture_id,
            architecture_revision=model.architecture_revision,
        )
        autoencoder_proof.validate(
            architecture_id=autoencoder.architecture_id,
            architecture_revision=autoencoder.architecture_revision,
        )
        if model.latent_channels != autoencoder.latent_channels:
            raise ValueError("Flow-DiT and autoencoder latent channels do not match")
        self.model, self.autoencoder = model, autoencoder
        self.conditioner, self.assets = conditioner, assets
        self.reference_conditioner = reference_conditioner
        self.edit_asset_loader = edit_asset_loader
        self.device = device or next(model.parameters()).device
        if next(model.parameters()).device != self.device or next(autoencoder.parameters()).device != self.device:
            raise ValueError("native models must already be loaded on the selected device")
        self.model.eval()
        self.autoencoder.eval()

    def execute(self, job: GenerationJob, context: WorkerExecutionContext) -> str:
        if job.operation not in (JobOperation.GENERATE, JobOperation.EDIT):
            raise BackendFailure("unsupported_image_operation", retryable=False)
        payload = job.payload
        model_id = payload.get("model_id", "default")
        if model_id != "default":
            raise BackendFailure("native_model_id_not_supported", retryable=False)
        prompt = payload.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise BackendFailure("invalid_prompt", retryable=False)
        width = _positive_int(payload, "width", 1024, maximum=4096)
        height = _positive_int(payload, "height", 1024, maximum=4096)
        steps = _positive_int(payload, "steps", 30, maximum=100)
        scale = self.autoencoder.spatial_downsample_factor
        patch = self.model.patch_size
        if width % (scale * patch) or height % (scale * patch):
            raise BackendFailure("dimensions_not_aligned", retryable=False)
        seed = payload.get("seed", 0)
        if type(seed) is not int or not 0 <= seed <= 2**63 - 1:
            raise BackendFailure("invalid_seed", retryable=False)
        generator = torch.Generator(device=self.device).manual_seed(seed)
        try:
            context.heartbeat(__import__("time").time())
            text, mask = _condition(
                self.conditioner, prompt, self.device,
                reference_conditioner=self.reference_conditioner, payload=payload,
                assets=self.assets, principal_context=context.principal_context,
            )
            latent_shape = (1, self.model.latent_channels, height // scale, width // scale)
            source_latents = None
            edit_mask = None
            if job.operation is JobOperation.EDIT:
                source_ref = payload.get("source_asset_id")
                mask_ref = payload.get("edit_mask_asset_id")
                if not isinstance(source_ref, str) or not source_ref:
                    raise BackendFailure("source_asset_required", retryable=False)
                if not isinstance(mask_ref, str) or not mask_ref:
                    raise BackendFailure("edit_mask_required", retryable=False)
                if self.edit_asset_loader is None:
                    raise BackendFailure("precision_edit_loader_unavailable", retryable=False)
                if payload.get("source_rights_verified") is not True:
                    raise BackendFailure("source_rights_not_confirmed", retryable=False)
                provenance = payload.get("source_rights_provenance")
                if not isinstance(provenance, str) or not provenance.strip():
                    raise BackendFailure("source_rights_provenance_required", retryable=False)
                principal = context.principal_context
                tenant_id = principal.tenant.tenant_id
                try:
                    edit_source = self.edit_asset_loader.load_source(
                        source_ref, tenant_id=tenant_id, principal_context=principal,
                    )
                    edit_mask_record = self.edit_asset_loader.load_mask(
                        mask_ref, tenant_id=tenant_id, principal_context=principal,
                    )
                except Exception as exc:
                    raise BackendFailure("precision_edit_assets_invalid", retryable=False) from exc
                if edit_source.profile_id != job.profile_id or edit_mask_record.profile_id != job.profile_id:
                    raise BackendFailure("precision_edit_profile_mismatch", retryable=False)
                if edit_source.width != width or edit_source.height != height:
                    raise BackendFailure("precision_edit_dimensions_mismatch", retryable=False)
                if edit_mask_record.width != width or edit_mask_record.height != height:
                    raise BackendFailure("precision_edit_mask_dimensions_mismatch", retryable=False)
                source = edit_source.pixels.to(
                    device=self.device, dtype=next(self.autoencoder.parameters()).dtype,
                )
                pixel_mask = edit_mask_record.values.to(device=self.device, dtype=source.dtype)
                source_latents, _, _ = self.autoencoder.encode(source, sample=False)
                edit_mask = torch.nn.functional.interpolate(
                    pixel_mask, size=latent_shape[-2:], mode="nearest",
                ).to(dtype=source_latents.dtype)
            with torch.inference_mode():
                def on_step(_step: int, _total: int) -> None:
                    if context.cancellation_requested():
                        raise BackendFailure("cancelled", retryable=False)
                    context.report_progress(_step, _total, __import__("time").time())

                latents = sample_flow(
                    self.model, shape=latent_shape, context=text, context_mask=mask,
                    steps=steps, device=self.device, generator=generator,
                    source_latents=source_latents, latent_edit_mask=edit_mask,
                    on_step=on_step,
                )
                image = self.autoencoder.decode(latents).clamp(-1, 1)
                if job.operation is JobOperation.EDIT:
                    image = torch.where(pixel_mask > 0.5, image, source)
            if context.cancellation_requested():
                raise BackendFailure("cancelled", retryable=False)
            context.heartbeat(__import__("time").time())
            if job.profile_id is None:
                raise BackendFailure("profile_required_for_output", retryable=False)
            return self.assets.save_image(
                image[0].detach().float().cpu(), profile_id=job.profile_id,
                context=context.principal_context,
            )
        except BackendFailure:
            raise
        except Exception as exc:
            raise BackendFailure("native_image_inference_failed") from exc


class NativeVideoBackend:
    """Video-Flow-DiT backend with framewise decoding through the native image VAE."""

    def __init__(
        self, *, model: VideoFlowDiT, autoencoder: NativeLatentAutoencoder,
        conditioner: TextConditioner, assets: PrivateAssetStore,
        model_proof: TrainedModelProof, autoencoder_proof: TrainedModelProof,
        reference_conditioner: NativeReferenceConditioner | None = None,
        device: torch.device | None = None,
    ) -> None:
        model_proof.validate(
            architecture_id=model.architecture_id,
            architecture_revision=model.architecture_revision,
        )
        autoencoder_proof.validate(
            architecture_id=autoencoder.architecture_id,
            architecture_revision=autoencoder.architecture_revision,
        )
        if model.latent_channels != autoencoder.latent_channels:
            raise ValueError("Video-Flow-DiT and autoencoder latent channels do not match")
        self.model, self.autoencoder = model, autoencoder
        self.conditioner, self.assets = conditioner, assets
        self.reference_conditioner = reference_conditioner
        self.device = device or next(model.parameters()).device
        if next(model.parameters()).device != self.device or next(autoencoder.parameters()).device != self.device:
            raise ValueError("native models must already be loaded on the selected device")
        self.model.eval()
        self.autoencoder.eval()

    def execute(self, job: GenerationJob, context: WorkerExecutionContext) -> str:
        if job.operation is not JobOperation.VIDEO:
            raise BackendFailure("unsupported_video_operation", retryable=False)
        payload = job.payload
        model_id = payload.get("model_id", "default")
        if model_id != "default":
            raise BackendFailure("native_model_id_not_supported", retryable=False)
        prompt = payload.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise BackendFailure("invalid_prompt", retryable=False)
        width = _positive_int(payload, "width", 512, maximum=2048)
        height = _positive_int(payload, "height", 512, maximum=2048)
        frames = _positive_int(payload, "frames", 16, maximum=96)
        fps = _positive_int(payload, "fps", 8, maximum=60)
        steps = _positive_int(payload, "steps", 24, maximum=80)
        scale, patch = self.autoencoder.spatial_downsample_factor, self.model.patch_size
        if width % (scale * patch) or height % (scale * patch):
            raise BackendFailure("dimensions_not_aligned", retryable=False)
        if frames % self.model.temporal_patch_size:
            raise BackendFailure("frame_count_not_aligned", retryable=False)
        seed = payload.get("seed", 0)
        if type(seed) is not int or not 0 <= seed <= 2**63 - 1:
            raise BackendFailure("invalid_seed", retryable=False)
        generator = torch.Generator(device=self.device).manual_seed(seed)
        try:
            context.heartbeat(__import__("time").time())
            text, mask = _condition(
                self.conditioner, prompt, self.device,
                reference_conditioner=self.reference_conditioner, payload=payload,
                assets=self.assets, principal_context=context.principal_context,
            )
            # If the visual encoder exposes its dedicated identity head, feed
            # those features through VideoFlowDiT's identity projection as well
            # as the shared text-conditioning path above. Older encoders retain
            # the shared-token fallback without breaking existing deployments.
            identity_features = None
            face_reference_id = payload.get("face_reference_id")
            encode_identity = getattr(self.reference_conditioner, "encode_identity_features", None)
            if face_reference_id is not None and callable(encode_identity):
                try:
                    identity_features = encode_identity(
                        face_reference_id, assets=self.assets,
                        context=context.principal_context, device=self.device,
                        character_id=payload.get("character_id"),
                        identity_profile_version=payload.get("identity_profile_version"),
                    )
                except Exception as exc:
                    raise BackendFailure("identity_feature_encoding_failed", retryable=False) from exc
                if (
                    not isinstance(identity_features, Tensor)
                    or identity_features.ndim != 3
                    or identity_features.shape[0] != 1
                    or identity_features.shape[-1] != 512
                    or identity_features.shape[1] < 1
                    or identity_features.shape[1] > 256
                    or not bool(torch.isfinite(identity_features).all())
                ):
                    raise BackendFailure("invalid_identity_features", retryable=False)
                identity_features = identity_features.to(
                    device=self.device, dtype=next(self.model.parameters()).dtype,
                )
            pose_sequence_id = payload.get("pose_sequence_reference_id")
            if pose_sequence_id is not None:
                encode_motion = getattr(self.reference_conditioner, "encode_pose_sequence", None)
                principal = context.principal_context
                profile_id = payload.get("profile_id") or job.profile_id
                if (
                    not isinstance(pose_sequence_id, str) or not pose_sequence_id
                    or not callable(encode_motion) or principal is None
                    or not isinstance(profile_id, str) or not profile_id
                ):
                    raise BackendFailure("pose_sequence_conditioner_unavailable", retryable=False)
                motion_tokens, motion_mask = encode_motion(
                    pose_sequence_id, profile_id=profile_id, frames=frames,
                    context=principal, device=self.device,
                )
                if (
                    motion_tokens.ndim != 3 or motion_tokens.shape[0] != 1
                    or motion_tokens.shape[2] != text.shape[2]
                    or motion_tokens.shape[1] < 1 or motion_tokens.shape[1] > 256
                    or motion_mask.shape != motion_tokens.shape[:2]
                    or not bool(torch.isfinite(motion_tokens).all())
                    or not bool(motion_mask.to(dtype=torch.bool).any(dim=1).all())
                ):
                    raise BackendFailure("invalid_pose_sequence_conditioning", retryable=False)
                if text.shape[1] + motion_tokens.shape[1] > 512:
                    raise BackendFailure("reference_context_limit_exceeded", retryable=False)
                text = torch.cat((text, motion_tokens.to(device=self.device, dtype=text.dtype)), dim=1)
                mask = torch.cat((mask, motion_mask.to(device=self.device, dtype=torch.bool)), dim=1)
            shape = (1, self.model.latent_channels, frames,
                     height // scale, width // scale)
            with torch.inference_mode():
                def on_step(_step: int, _total: int) -> None:
                    if context.cancellation_requested():
                        raise BackendFailure("cancelled", retryable=False)
                    context.report_progress(_step, _total, __import__("time").time())

                latents = sample_video_flow(
                    self.model, shape=shape, steps=steps, device=self.device,
                    generator=generator, text_context=text, text_mask=mask,
                    identity_features=identity_features,
                    on_step=on_step,
                )
                batch = latents.permute(0, 2, 1, 3, 4).reshape(
                    frames, self.model.latent_channels, height // scale, width // scale
                )
                decoded = self.autoencoder.decode(batch).clamp(-1, 1)
            if context.cancellation_requested():
                raise BackendFailure("cancelled", retryable=False)
            context.heartbeat(__import__("time").time())
            if job.profile_id is None:
                raise BackendFailure("profile_required_for_output", retryable=False)
            return self.assets.save_video(
                decoded.detach().float().cpu(), fps=fps, profile_id=job.profile_id,
                context=context.principal_context,
            )
        except BackendFailure:
            raise
        except Exception as exc:
            raise BackendFailure("native_video_inference_failed") from exc
