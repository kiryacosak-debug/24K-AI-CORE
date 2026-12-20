"""Checkpoint-gated visual reference conditioning for native image/video backends.

This adapter converts authorized private face, pose, and general image assets
into token sequences in the shared text-context space used by native DiT models.
It deliberately refuses inference until its own trained projection checkpoint
and the role-specific face/pose extractors are supplied.
"""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Mapping

import torch
from PIL import Image
from torch import Tensor, nn

from core24k.auth.session import PrincipalContext
from core24k.jobs.checkpoints import load_verified_checkpoint
from core24k.jobs.native_backend import NativeReferenceConditioner, TrainedModelProof
from core24k.models.vision_encoder import NativeVisionEncoder
from core24k.identity.private_asset_loader import PrivateAssetIdentityReferenceLoader
from core24k.storage.private_assets import AssetKind, PrivateAssetService


@dataclass(frozen=True)
class NativeReferenceConfig:
    context_dim: int = 768
    image_size: int = 160
    vision_width: int = 384
    vision_depth: int = 8
    vision_heads: int = 6
    patch_size: int = 16
    max_patches: int = 4096

    def to_dict(self) -> dict[str, int]:
        return {
            "context_dim": self.context_dim,
            "image_size": self.image_size,
            "vision_width": self.vision_width,
            "vision_depth": self.vision_depth,
            "vision_heads": self.vision_heads,
            "patch_size": self.patch_size,
            "max_patches": self.max_patches,
        }


class NativeReferenceProjection(nn.Module):
    """Trainable visual token adapter shared by image and video generators."""

    architecture_id = "24k-native-reference-projection"
    architecture_revision = "2"

    def __init__(self, config: NativeReferenceConfig) -> None:
        super().__init__()
        if config.context_dim <= 0 or config.image_size <= 0:
            raise ValueError("reference context and image dimensions must be positive")
        if config.image_size % config.patch_size:
            raise ValueError("reference image_size must be divisible by patch_size")
        self.config = config
        self.vision = NativeVisionEncoder(
            width=config.vision_width,
            depth=config.vision_depth,
            heads=config.vision_heads,
            patch_size=config.patch_size,
            max_patches=config.max_patches,
            projection_dim=config.context_dim,
        )
        self.image_projection = nn.Linear(config.vision_width, config.context_dim)
        self.face_projection = nn.Sequential(
            nn.Linear(512, config.context_dim),
            nn.LayerNorm(config.context_dim),
        )
        self.pose_projection = nn.Sequential(
            nn.Linear(3, config.context_dim),
            nn.LayerNorm(config.context_dim),
        )
        self.face_role = nn.Parameter(torch.zeros(1, 1, config.context_dim))
        self.pose_role = nn.Parameter(torch.zeros(1, 1, config.context_dim))
        self.image_role = nn.Parameter(torch.zeros(1, 1, config.context_dim))
        nn.init.normal_(self.face_role, std=0.02)
        nn.init.normal_(self.pose_role, std=0.02)
        nn.init.normal_(self.image_role, std=0.02)

    def image_tokens(self, image: Tensor) -> Tensor:
        encoded = self.vision(image)
        return self.image_projection(encoded.tokens) + self.image_role

    def face_tokens(self, embedding: Tensor) -> Tensor:
        if embedding.shape != (1, 512):
            raise ValueError("face identity extractor must return [1,512]")
        return self.face_projection(embedding).unsqueeze(1) + self.face_role

    def pose_tokens(self, keypoints: Tensor) -> Tensor:
        if keypoints.ndim != 3 or keypoints.shape[0] != 1 or keypoints.shape[2] != 3:
            raise ValueError("pose extractor must return [1,keypoints,3]")
        if keypoints.shape[1] < 1 or keypoints.shape[1] > 256:
            raise ValueError("pose keypoint count must be between 1 and 256")
        return self.pose_projection(keypoints) + self.pose_role

    def pose_sequence_tokens(self, keypoints: Tensor) -> Tensor:
        """Encode a bounded frame-aligned pose sequence as ordered motion tokens.

        Each frame yields a confidence-aware mean and spread token. The fixed
        sinusoidal time code preserves temporal order without inventing trained
        weights; the projection itself remains checkpoint-trained.
        """
        if keypoints.ndim != 4 or keypoints.shape[0] != 1 or keypoints.shape[-1] != 3:
            raise ValueError("pose sequence must have shape [1,T,K,3]")
        _, frame_count, keypoint_count, _ = keypoints.shape
        if not 2 <= frame_count <= 128 or not 1 <= keypoint_count <= 256:
            raise ValueError("pose sequence frame/keypoint count is outside bounds")
        if not bool(torch.isfinite(keypoints).all()):
            raise ValueError("pose sequence must contain finite values")
        if bool(torch.any((keypoints[..., :2] < 0) | (keypoints[..., :2] > 1))):
            raise ValueError("pose sequence coordinates must be normalized to [0,1]")
        if bool(torch.any((keypoints[..., 2] < 0) | (keypoints[..., 2] > 1))):
            raise ValueError("pose sequence confidence must be in [0,1]")
        if bool(torch.any(keypoints[..., 2].sum(dim=2) <= 0)):
            raise ValueError("every pose frame must contain at least one confident keypoint")
        encoded = self.pose_projection(keypoints)
        confidence = keypoints[..., 2:3].clamp(0, 1)
        weights = confidence / confidence.sum(dim=2, keepdim=True).clamp_min(1e-6)
        mean = (encoded * weights).sum(dim=2)
        variance = ((encoded - mean.unsqueeze(2)).square() * weights).sum(dim=2)
        spread = variance.clamp_min(0).sqrt()
        dimension = self.config.context_dim
        position = torch.arange(frame_count, device=keypoints.device, dtype=keypoints.dtype)
        frequencies = torch.exp(
            torch.arange(0, dimension, 2, device=keypoints.device, dtype=keypoints.dtype)
            * (-torch.log(torch.tensor(10000.0, device=keypoints.device, dtype=keypoints.dtype)) / dimension)
        )
        angles = position[:, None] * frequencies[None, :]
        temporal = torch.zeros((frame_count, dimension), device=keypoints.device, dtype=keypoints.dtype)
        temporal[:, 0::2] = torch.sin(angles)
        if dimension > 1:
            temporal[:, 1::2] = torch.cos(angles[:, :temporal[:, 1::2].shape[1]])
        role = self.pose_role.to(device=keypoints.device, dtype=keypoints.dtype)
        tokens = torch.stack((mean + role[:, 0] + temporal[None], spread + temporal[None]), dim=2)
        return tokens.reshape(1, frame_count * 2, dimension)

    def forward(self, image: Tensor) -> Tensor:
        """Trainable general-image path; role-specific paths are explicit methods."""
        return self.image_tokens(image)


class LoadedNativeReferenceConditioner(NativeReferenceConditioner):
    """Tenant-authorized adapter backed by a verified, trained projection checkpoint."""

    def __init__(
        self,
        *,
        model: NativeReferenceProjection,
        proof: TrainedModelProof,
        face_extractor: Any,
        pose_extractor: Any,
        identity_reference_loader: PrivateAssetIdentityReferenceLoader,
        identity_profile_registry: Any,
        device: torch.device,
        pose_sequence_loader: Any | None = None,
    ) -> None:
        proof.validate(
            architecture_id=model.architecture_id,
            architecture_revision=model.architecture_revision,
        )
        if not callable(getattr(face_extractor, "extract_identity_features", None)):
            raise TypeError("a loaded face identity extractor is required")
        if not callable(getattr(pose_extractor, "extract_pose_keypoints", None)):
            raise TypeError("a loaded whole-body pose extractor is required")
        self.model = model.to(device).eval()
        self.proof = proof
        if not callable(getattr(identity_reference_loader, "load", None)):
            raise TypeError("tenant-bound canonical identity reference loader is required")
        if not callable(getattr(identity_profile_registry, "for_context", None)):
            raise TypeError("canonical identity profile registry with for_context() is required")
        self.face_extractor = face_extractor
        self.pose_extractor = pose_extractor
        self.identity_reference_loader = identity_reference_loader
        self.identity_profile_registry = identity_profile_registry
        if pose_sequence_loader is not None and not callable(
            getattr(pose_sequence_loader, "load_pose_sequence", None)
        ):
            raise TypeError("pose sequence loader must implement load_pose_sequence()")
        self.pose_sequence_loader = pose_sequence_loader
        self.device = device
        self.context_dim = model.config.context_dim

    @staticmethod
    def _read_asset(
        asset_ref: str,
        *,
        assets: object,
        context: object,
    ) -> bytes:
        service = getattr(assets, "service", None)
        if not isinstance(service, PrivateAssetService):
            raise TypeError("native reference conditioning requires PrivateAssetService")
        if not isinstance(context, PrincipalContext):
            raise PermissionError("verified principal context is required")
        record, content = service.read_private_asset(asset_ref, context)
        if record.asset_kind in (AssetKind.FACE_REFERENCE, AssetKind.POSE_REFERENCE):
            raise PermissionError(
                "face and pose assets must be accessed through canonical identity references"
            )
        if record.asset_kind is AssetKind.AUDIO_INPUT:
            raise PermissionError("audio assets cannot be used as visual references")
        if not content:
            raise ValueError("private visual reference is empty")
        return content

    def _load_canonical_reference(
        self,
        reference_id: str,
        role: str,
        *,
        context: PrincipalContext,
        character_id: str | None,
        identity_profile_version: int | None,
    ) -> bytes:
        if not isinstance(character_id, str) or not character_id.strip():
            raise PermissionError("canonical face/pose conditioning requires character_id")
        if identity_profile_version is not None and (
            type(identity_profile_version) is not int or identity_profile_version < 1
        ):
            raise ValueError("identity_profile_version must be a positive integer")
        registry = self.identity_profile_registry.for_context(context)
        profile = registry.get(character_id, identity_profile_version)
        expected = (
            profile.canonical_face_reference_id
            if role == "face" else profile.canonical_pose_reference_id
        )
        if not expected or reference_id != expected:
            raise PermissionError(
                f"{role} reference does not match the selected canonical identity profile"
            )
        loaded = self.identity_reference_loader.load(
            reference_id,
            tenant_id=context.tenant.tenant_id,
            principal_context=context,
        )
        if not loaded.rights_verified or not loaded.provenance.strip():
            raise PermissionError("canonical reference rights attestation is missing")
        return loaded.content

    def encode_pose_sequence(
        self,
        asset_ref: str,
        *,
        profile_id: str,
        frames: int,
        context: PrincipalContext,
        device: torch.device,
    ) -> tuple[Tensor, Tensor]:
        """Resolve a private, profile-bound motion asset into native video tokens."""
        if self.pose_sequence_loader is None:
            raise RuntimeError("native pose-sequence conditioning is not configured")
        if not isinstance(context, PrincipalContext):
            raise PermissionError("verified principal context is required")
        target_device = torch.device(device)
        if target_device != self.device:
            raise ValueError("reference conditioner and native generator must share a device")
        keypoints = self.pose_sequence_loader.load_pose_sequence(
            asset_ref,
            tenant_id=context.tenant.tenant_id,
            profile_id=profile_id,
            frames=frames,
            principal_context=context,
        )
        if not isinstance(keypoints, Tensor):
            raise TypeError("pose sequence loader must return a torch tensor")
        keypoints = keypoints.to(
            device=self.device, dtype=next(self.model.parameters()).dtype,
        )
        with torch.inference_mode():
            tokens = self.model.pose_sequence_tokens(keypoints)
        if tokens.ndim != 3 or tokens.shape[0] != 1 or tokens.shape[1] > 256:
            raise ValueError("native pose-sequence tokens exceed the bounded context contract")
        if tokens.shape[2] != self.context_dim or not bool(torch.isfinite(tokens).all()):
            raise ValueError("native pose-sequence tokens are invalid")
        mask = torch.ones(tokens.shape[:2], device=target_device, dtype=torch.bool)
        return tokens.to(device=target_device), mask

    def encode(
        self,
        asset_ref: str,
        role: str,
        *,
        assets: object,
        context: object,
        device: torch.device,
        character_id: str | None = None,
        identity_profile_version: int | None = None,
    ) -> tuple[Tensor, Tensor]:
        if role not in {"face", "pose", "reference"}:
            raise ValueError("unsupported visual reference role")
        if not isinstance(context, PrincipalContext):
            raise PermissionError("verified principal context is required")
        if role in {"face", "pose"}:
            content = self._load_canonical_reference(
                asset_ref, role, context=context, character_id=character_id,
                identity_profile_version=identity_profile_version,
            )
        else:
            content = self._read_asset(
                asset_ref, assets=assets, context=context,
            )
        target_device = torch.device(device)
        if target_device != self.device:
            raise ValueError("reference conditioner and native generator must share a device")
        with torch.inference_mode():
            if role == "face":
                embedding = self.face_extractor.extract_identity_features(content)
                tokens = self.model.face_tokens(
                    embedding.to(device=self.device, dtype=next(self.model.parameters()).dtype)
                )
            elif role == "pose":
                keypoints = self.pose_extractor.extract_pose_keypoints(content)
                tokens = self.model.pose_tokens(
                    keypoints.to(device=self.device, dtype=next(self.model.parameters()).dtype)
                )
            else:
                with Image.open(BytesIO(content)) as source:
                    rgb = source.convert("RGB").resize(
                        (self.model.config.image_size, self.model.config.image_size),
                        Image.Resampling.LANCZOS,
                    )
                    import numpy as np
                    array = np.asarray(rgb, dtype=np.float32).copy() / 255.0
                image = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
                image = image.to(
                    device=self.device, dtype=next(self.model.parameters()).dtype,
                )
                tokens = self.model.image_tokens(image)
        tokens = tokens.to(device=target_device)
        if tokens.ndim != 3 or tokens.shape[0] != 1:
            raise ValueError("native visual conditioner returned malformed token dimensions")
        if tokens.shape[1] < 1 or tokens.shape[1] > 256:
            raise ValueError("native visual conditioner token count is outside the allowed range")
        if tokens.shape[2] != self.context_dim or not bool(torch.isfinite(tokens).all()):
            raise ValueError("native visual conditioner returned invalid context features")
        mask = torch.ones(tokens.shape[:2], device=target_device, dtype=torch.bool)
        return tokens, mask


def load_native_reference_conditioner(
    *,
    checkpoint_path: str | Path,
    manifest_path: str | Path,
    config: NativeReferenceConfig,
    face_extractor: Any,
    pose_extractor: Any,
    identity_reference_loader: PrivateAssetIdentityReferenceLoader,
    identity_profile_registry: Any,
    device: torch.device | str = "cpu",
    pose_sequence_loader: Any | None = None,
    manifest_public_key: bytes | None = None,
) -> LoadedNativeReferenceConditioner:
    """Load only a SHA-256 verified, architecture-matched trained reference model."""
    selected_device = torch.device(device)
    model = NativeReferenceProjection(config)
    loaded = load_verified_checkpoint(
        checkpoint_path,
        manifest_path,
        model=model,
        architecture_id=model.architecture_id,
        architecture_revision=model.architecture_revision,
        device=selected_device,
        manifest_public_key=manifest_public_key,
    )
    if loaded.config != config.to_dict():
        raise ValueError("native reference checkpoint config does not match requested architecture")
    return LoadedNativeReferenceConditioner(
        model=model,
        proof=loaded.proof,
        face_extractor=face_extractor,
        pose_extractor=pose_extractor,
        identity_reference_loader=identity_reference_loader,
        identity_profile_registry=identity_profile_registry,
        device=selected_device,
        pose_sequence_loader=pose_sequence_loader,
    )
