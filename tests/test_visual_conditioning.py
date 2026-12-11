from __future__ import annotations

import pytest

from core24k.conditioning.visual import (
    EditCondition, IdentityCondition, PoseCondition, PoseKeypoint, Provenance,
    SpatialCondition, VisualConditionBundle,
)

P = Provenance("test-preprocessor", "1.0", "fixture-001", True)


def test_valid_visual_bundle() -> None:
    bundle = VisualConditionBundle(
        identity=IdentityCondition((0.1, 0.2), "encoder", "r1", "aligned-112", .9, P),
        pose=PoseCondition((PoseKeypoint(.5, .2, .99, "nose"),), 512, 512, "normalized_xy", P),
        depth=SpatialCondition((0.0, .5, 1.0, .25), 1, 2, 2, (0.0, 1.0), "relative", P),
        edit=EditCondition(2, 2, bytes((255, 0, 0, 0)), bytes((0, 255, 255, 255)), P),
    )
    bundle.validate()


def test_identity_rejects_unverified_provenance() -> None:
    condition = IdentityCondition((.1,), "encoder", "r1", "aligned", .9,
                                  Provenance("x", "1", "id", False))
    with pytest.raises(ValueError, match="rights"):
        condition.validate()


def test_pose_rejects_out_of_frame_coordinates() -> None:
    condition = PoseCondition((PoseKeypoint(1.2, .2, .9, "wrist"),), 100, 100,
                              "normalized_xy", P)
    with pytest.raises(ValueError, match="normalized"):
        condition.validate()


def test_spatial_map_checks_shape_and_range() -> None:
    condition = SpatialCondition((0.0, 2.0), 1, 1, 2, (0.0, 1.0), "relative", P)
    with pytest.raises(ValueError, match="range"):
        condition.validate()


def test_edit_masks_cannot_overlap() -> None:
    condition = EditCondition(2, 1, bytes((255, 0)), bytes((255, 0)), P)
    with pytest.raises(ValueError, match="overlap"):
        condition.validate()
