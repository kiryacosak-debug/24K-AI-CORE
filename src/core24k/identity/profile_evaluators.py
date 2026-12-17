"""Canonical-profile-bound identity evaluators for generated images and video.

Feature extraction remains deployment supplied. This module owns reference
resolution, tenant asset loading, calibrated similarity gates, and report
composition; it does not pretend an untrained encoder is production quality.
"""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from typing import Any, Protocol, Sequence

from .evaluator import IdentityReport, evaluate_identity
from core24k.auth.session import PrincipalContext
from .profile import CharacterIdentityProfileRegistry
from .reference_bank import IdentityReferenceBank


class IdentityFeatureExtractor(Protocol):
    def extract_identity_features(self, image: bytes) -> Any: ...


class TenantIdentityAssetLoader(Protocol):
    def load(self, reference_id: str, *, tenant_id: str, principal_context: PrincipalContext | None = None) -> Any: ...


@dataclass(frozen=True)
class CanonicalProfileImageReport:
    accepted: bool
    score: float
    max_relative_delta: float
    ratio_deltas: dict[str, float]
    reason: str | None
    identity: IdentityReport
    geometry: Any


class CanonicalProfileImageEvaluator:
    """Apply one profile's face identity and body geometry gates to an image."""

    def __init__(
        self,
        *,
        profile_registry: CharacterIdentityProfileRegistry,
        reference_bank: IdentityReferenceBank,
        asset_loader: TenantIdentityAssetLoader,
        identity_extractor: IdentityFeatureExtractor,
        geometry_evaluator_factory: Any | None,
        tenant_id: str,
        character_id: str,
        principal_context: PrincipalContext | None = None,
        profile_version: int | None = None,
        min_similarity: float = 0.72,
        min_face_quality: float = 0.0,
        face_quality_extractor: Any | None = None,
    ) -> None:
        if not tenant_id.strip() or not character_id.strip():
            raise ValueError("tenant and character IDs are required")
        if not 0.0 <= min_similarity <= 1.0 or not 0.0 <= min_face_quality <= 1.0:
            raise ValueError("identity thresholds must be in [0, 1]")
        self.profile = profile_registry.get(character_id, profile_version)
        if self.profile.body_geometry is not None and geometry_evaluator_factory is None:
            raise RuntimeError("canonical body geometry exists but no landmark evaluator is configured")
        self.reference_bank = reference_bank
        self.asset_loader = asset_loader
        self.identity_extractor = identity_extractor
        self.geometry_evaluator_factory = geometry_evaluator_factory
        self.tenant_id = tenant_id
        self.min_similarity = min_similarity
        self.min_face_quality = min_face_quality
        self.face_quality_extractor = face_quality_extractor
        face = reference_bank.get(self.profile.canonical_face_reference_id)
        if face.character_id != character_id:
            raise PermissionError("canonical face reference character mismatch")
        asset = asset_loader.load(self.profile.canonical_face_reference_id, tenant_id=tenant_id, principal_context=principal_context)
        asset.validate()
        if asset.reference_id != self.profile.canonical_face_reference_id:
            raise PermissionError("identity loader returned a different reference")
        self.reference_embedding = self._embedding(identity_extractor.extract_identity_features(asset.content))
        self.geometry_evaluator = (
            geometry_evaluator_factory(self.profile.body_geometry)
            if self.profile.body_geometry is not None else None
        )

    @staticmethod
    def _embedding(value: Any) -> tuple[float, ...]:
        if hasattr(value, "detach"):
            value = value.detach().to(device="cpu").reshape(-1).tolist()
        elif hasattr(value, "tolist"):
            value = value.tolist()
        if value and isinstance(value[0], list):
            value = value[0]
        return tuple(float(x) for x in value)

    def evaluate(self, image: Any) -> CanonicalProfileImageReport:
        try:
            import numpy as np
            import torch
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError("canonical identity evaluation requires numpy, torch and Pillow") from exc
        values = image.detach().to(device="cpu", dtype=torch.float32).numpy()
        if values.ndim != 3 or values.shape[0] != 3 or not np.isfinite(values).all():
            raise ValueError("identity evaluator requires a finite [3,H,W] image tensor")
        pixels = np.rint(np.clip(np.transpose(values, (1, 2, 0)), 0.0, 1.0) * 255).astype(np.uint8)
        buffer = BytesIO()
        Image.fromarray(pixels, mode="RGB").save(buffer, format="PNG")
        payload = buffer.getvalue()
        candidate = self._embedding(self.identity_extractor.extract_identity_features(payload))
        quality = (
            float(self.face_quality_extractor(payload))
            if self.face_quality_extractor is not None else 1.0
        )
        identity = evaluate_identity(
            [self.reference_embedding], candidate,
            min_similarity=self.min_similarity,
            face_quality=quality,
            min_face_quality=self.min_face_quality,
        )
        geometry = self.geometry_evaluator.evaluate(image) if self.geometry_evaluator is not None else None
        accepted = identity.accepted and (geometry.accepted if geometry is not None else True)
        reasons = [reason for reason in (identity.reason, getattr(geometry, "reason", None)) if reason]
        return CanonicalProfileImageReport(
            accepted=accepted,
            score=min(identity.similarity, float(geometry.score)) if geometry is not None else identity.similarity,
            max_relative_delta=float(geometry.max_relative_delta) if geometry is not None else 0.0,
            ratio_deltas=dict(geometry.ratio_deltas) if geometry is not None else {},
            reason="; ".join(reasons) or None,
            identity=identity,
            geometry=geometry,
        )


class CanonicalProfileVideoEvaluator:
    """Overlay profile-matched face similarity onto every temporal frame signal."""

    def __init__(
        self,
        *,
        base_evaluator: Any,
        profile_registry: CharacterIdentityProfileRegistry,
        reference_bank: IdentityReferenceBank,
        asset_loader: TenantIdentityAssetLoader,
        identity_extractor: IdentityFeatureExtractor,
        tenant_id: str,
        character_id: str,
        profile_version: int | None = None,
        min_similarity: float = 0.72,
        principal_context: PrincipalContext | None = None,
    ) -> None:
        if not callable(getattr(base_evaluator, "evaluate", None)):
            raise TypeError("base evaluator must provide evaluate()")
        self.base_evaluator = base_evaluator
        self.profile = profile_registry.get(character_id, profile_version)
        if not tenant_id.strip():
            raise ValueError("tenant ID is required")
        if not 0.0 <= min_similarity <= 1.0:
            raise ValueError("min_similarity must be in [0, 1]")
        reference_bank.get(self.profile.canonical_face_reference_id)
        asset = asset_loader.load(self.profile.canonical_face_reference_id, tenant_id=tenant_id, principal_context=principal_context)
        asset.validate()
        if asset.reference_id != self.profile.canonical_face_reference_id:
            raise PermissionError("identity loader returned a different reference")
        self.identity_extractor = identity_extractor
        self.reference_embedding = CanonicalProfileImageEvaluator._embedding(
            identity_extractor.extract_identity_features(asset.content)
        )
        self.min_similarity = min_similarity

    def evaluate(self, frames: Any) -> list[Any]:
        import numpy as np
        import torch
        from PIL import Image
        from dataclasses import replace
        signals = self.base_evaluator.evaluate(frames)
        values = frames.detach().to(device="cpu", dtype=torch.float32).numpy()
        if values.ndim != 4 or values.shape[1] != 3 or len(values) != len(signals):
            raise ValueError("video identity evaluator requires [T,3,H,W] and one base signal per frame")
        by_index = {signal.index: signal for signal in signals}
        if len(by_index) != len(signals) or set(by_index) != set(range(len(values))):
            raise ValueError("base evaluator must cover every frame exactly once")
        result = []
        for index, frame in enumerate(values):
            pixels = np.rint(np.clip(np.transpose(frame, (1, 2, 0)), 0.0, 1.0) * 255).astype(np.uint8)
            buffer = BytesIO()
            Image.fromarray(pixels, mode="RGB").save(buffer, format="PNG")
            embedding = CanonicalProfileImageEvaluator._embedding(
                self.identity_extractor.extract_identity_features(buffer.getvalue())
            )
            from .evaluator import cosine_similarity
            score = max(0.0, cosine_similarity(self.reference_embedding, embedding))
            result.append(replace(
                by_index[index],
                identity_score=min(by_index[index].identity_score, score),
            ))
        return result



class CanonicalProfileImageEvaluatorFactory:
    """Create a tenant-bound canonical image quality evaluator per request."""

    def __init__(
        self, *, profile_registry: Any, reference_bank: Any, asset_loader: Any,
        identity_extractor: IdentityFeatureExtractor,
        geometry_evaluator_factory: Any | None = None,
        min_similarity: float = 0.72, min_face_quality: float = 0.0,
        face_quality_extractor: Any | None = None,
    ) -> None:
        self.profile_registry = profile_registry
        self.reference_bank = reference_bank
        self.asset_loader = asset_loader
        self.identity_extractor = identity_extractor
        self.geometry_evaluator_factory = geometry_evaluator_factory
        self.min_similarity = min_similarity
        self.min_face_quality = min_face_quality
        self.face_quality_extractor = face_quality_extractor

    def for_request(
        self, request: Any, *, tenant_id: str,
        principal_context: PrincipalContext | None,
    ) -> CanonicalProfileImageEvaluator | None:
        if not request.character_id:
            return None
        if principal_context is None or principal_context.tenant.tenant_id != tenant_id:
            raise PermissionError("verified principal context is required for canonical quality evaluation")
        registry = self.profile_registry
        bank = self.reference_bank
        if callable(getattr(registry, "for_context", None)):
            registry = registry.for_context(principal_context)
        if callable(getattr(bank, "for_context", None)):
            bank = bank.for_context(principal_context)
        return CanonicalProfileImageEvaluator(
            profile_registry=registry,
            reference_bank=bank,
            asset_loader=self.asset_loader,
            identity_extractor=self.identity_extractor,
            geometry_evaluator_factory=self.geometry_evaluator_factory,
            tenant_id=tenant_id,
            character_id=request.character_id,
            profile_version=request.identity_profile_version,
            min_similarity=self.min_similarity,
            min_face_quality=self.min_face_quality,
            face_quality_extractor=self.face_quality_extractor,
            principal_context=principal_context,
        )



class CanonicalProfileVideoEvaluatorFactory:
    """Wrap a configured temporal evaluator with per-character face continuity."""

    def __init__(
        self, *, base_evaluator: Any, profile_registry: Any, reference_bank: Any,
        asset_loader: Any, identity_extractor: IdentityFeatureExtractor,
        min_similarity: float = 0.72,
    ) -> None:
        if not callable(getattr(base_evaluator, "evaluate", None)):
            raise TypeError("base temporal evaluator must provide evaluate()")
        self.base_evaluator = base_evaluator
        self.profile_registry = profile_registry
        self.reference_bank = reference_bank
        self.asset_loader = asset_loader
        self.identity_extractor = identity_extractor
        self.min_similarity = min_similarity

    def for_request(
        self, request: Any, *, tenant_id: str,
        principal_context: PrincipalContext | None,
    ) -> Any:
        if not request.character_id:
            return self.base_evaluator
        if principal_context is None or principal_context.tenant.tenant_id != tenant_id:
            raise PermissionError("verified principal context is required for video identity evaluation")
        registry = self.profile_registry
        bank = self.reference_bank
        if callable(getattr(registry, "for_context", None)):
            registry = registry.for_context(principal_context)
        if callable(getattr(bank, "for_context", None)):
            bank = bank.for_context(principal_context)
        return CanonicalProfileVideoEvaluator(
            base_evaluator=self.base_evaluator,
            profile_registry=registry,
            reference_bank=bank,
            asset_loader=self.asset_loader,
            identity_extractor=self.identity_extractor,
            tenant_id=tenant_id,
            character_id=request.character_id,
            profile_version=request.identity_profile_version,
            min_similarity=self.min_similarity,
            principal_context=principal_context,
        )
