from .runtime import EDifFIQAOnnx, YuNetAuraFacePipeline
from .evaluator import (
    IdentityReport,
    build_reference_template,
    cosine_similarity,
    evaluate_identity,
    evaluate_identity_sequence,
)

__all__ = [
    "EDifFIQAOnnx",
    "YuNetAuraFacePipeline",
    "IdentityReport",
    "build_reference_template",
    "cosine_similarity",
    "evaluate_identity",
    "evaluate_identity_sequence",
]

from .body_geometry import (
    BodyGeometryMeasurement,
    BodyGeometryProfile,
    BodyGeometryReport,
    build_body_geometry_profile,
    evaluate_body_geometry,
    evaluate_body_geometry_sequence,
    measure_body_geometry,
)

__all__ += [
    "BodyGeometryMeasurement",
    "BodyGeometryProfile",
    "BodyGeometryReport",
    "build_body_geometry_profile",
    "evaluate_body_geometry",
    "evaluate_body_geometry_sequence",
    "measure_body_geometry",
]

from .image_geometry import BodyGeometryImageEvaluator, ImageLandmarkExtractor

__all__ += ["BodyGeometryImageEvaluator", "ImageLandmarkExtractor"]

from .profile import CharacterIdentityProfile, CharacterIdentityProfileRegistry

__all__ += ["CharacterIdentityProfile", "CharacterIdentityProfileRegistry"]

from .profile_evaluators import (
    CanonicalProfileImageEvaluator,
    CanonicalProfileImageEvaluatorFactory,
    CanonicalProfileImageReport,
    CanonicalProfileVideoEvaluator,
    CanonicalProfileVideoEvaluatorFactory,
)

__all__ += [
    "CanonicalProfileImageEvaluator",
    "CanonicalProfileImageEvaluatorFactory",
    "CanonicalProfileImageReport",
    "CanonicalProfileVideoEvaluator",
    "CanonicalProfileVideoEvaluatorFactory",
]

from .postgres_profiles import PostgresCharacterIdentityProfileRegistry

__all__ += ["PostgresCharacterIdentityProfileRegistry"]

from .postgres_references import (
    PostgresIdentityReferenceBank,
    TenantBoundIdentityReferenceBank,
)

__all__ += [
    "PostgresIdentityReferenceBank",
    "TenantBoundIdentityReferenceBank",
]

from .private_asset_loader import PrivateAssetIdentityReferenceLoader

__all__ += ["PrivateAssetIdentityReferenceLoader"]
