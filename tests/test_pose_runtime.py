from hashlib import sha256

import numpy as np
import pytest

from core24k.pose.runtime import (
    OnnxWholeBodyPoseRuntime,
    PoseModelManifest,
    parse_pose_output,
    verify_pose_model,
)


def manifest(**overrides):
    values = dict(
        model_id="24k-cleared-pose-test",
        sha256=sha256(b"test-model").hexdigest(),
        input_width=64,
        input_height=64,
        keypoint_count=17,
        code_license="Apache-2.0",
        weights_license="24K internal weights",
        training_data_rights="documented cleared synthetic dataset",
        commercial_use_allowed=True,
        rights_verified=True,
        provenance_url="https://example.invalid/model-card",
    )
    values.update(overrides)
    return PoseModelManifest(**values)


def test_manifest_requires_explicit_rights_and_verified_commercial_permission():
    with pytest.raises(ValueError, match="rights are verified"):
        manifest(rights_verified=False)
    with pytest.raises(ValueError, match="explicitly documented"):
        manifest(training_data_rights="")


def test_unverified_or_noncommercial_model_is_blocked_before_loading(tmp_path):
    model = tmp_path / "pose.onnx"
    model.write_bytes(b"test-model")
    with pytest.raises(PermissionError, match="not approved"):
        OnnxWholeBodyPoseRuntime(
            model, manifest(commercial_use_allowed=False),
        )
    with pytest.raises(PermissionError, match="not verified"):
        OnnxWholeBodyPoseRuntime(
            model, manifest(commercial_use_allowed=False, rights_verified=False),
        )


def test_checksum_is_mandatory_and_verified(tmp_path):
    model = tmp_path / "pose.onnx"
    model.write_bytes(b"test-model")
    verify_pose_model(model, sha256(b"test-model").hexdigest())
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_pose_model(model, sha256(b"other").hexdigest())


def test_standardized_pose_output_parses_multiple_people():
    raw = np.zeros((1, 2, 17, 3), dtype=np.float32)
    raw[..., :2] = .5
    raw[..., 2] = .9
    result = parse_pose_output(raw, keypoint_count=17, model_id="test")
    assert len(result) == 2
    assert len(result[0].keypoints) == 17
    assert result[1].person_index == 1


def test_standardized_pose_output_rejects_bad_shapes_and_values():
    with pytest.raises(ValueError, match="shape"):
        parse_pose_output(np.zeros((1, 16, 3)), keypoint_count=17, model_id="test")
    invalid = np.zeros((1, 17, 3), dtype=np.float32)
    invalid[0, 0, 2] = 2
    with pytest.raises(ValueError, match="confidence"):
        parse_pose_output(invalid, keypoint_count=17, model_id="test")


def test_model_manifest_rejects_bad_hash_and_input_size():
    with pytest.raises(ValueError, match="SHA-256"):
        manifest(sha256="abc")
    with pytest.raises(ValueError, match="at least 32"):
        manifest(input_width=16)
