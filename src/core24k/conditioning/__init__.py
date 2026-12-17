"""Multi-channel conditioning contracts and runtime reference resolvers."""
from .image_references import (
    CharacterReferenceConditioning,
    ReferenceAsset,
    TenantReferenceLoader,
)

__all__ = [
    "CharacterVideoConditioning", "TenantPoseSequenceLoader", "VideoConditioning", "VideoConditioningResolver",
    "CharacterReferenceConditioning",
    "ReferenceAsset",
    "TenantReferenceLoader",
]

from .video_references import CharacterVideoConditioning, TenantPoseSequenceLoader, VideoConditioning, VideoConditioningResolver
