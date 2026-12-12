import hashlib
import argparse
import pytest
torch = pytest.importorskip("torch")

from core24k.contracts import ComponentLicense, TaskType
from core24k.factory.manifest import ModelManifest
from core24k.models.flow_dit import FlowDiT
from core24k.registry.checkpoints import VerifiedCheckpointLoader

LICENSE = ComponentLicense("24K Flow-DiT", "1", "MIT", "https://example.invalid/license", "code", True, True)

def manifest_for(path, *, digest=None):
    raw = path.read_bytes()
    return ModelManifest(
        model_id="24k-flow-test", version="1",
        tasks=(TaskType.TEXT_TO_IMAGE,),
        code=LICENSE, weights=LICENSE,
        checkpoint_sha256=digest or hashlib.sha256(raw).hexdigest(),
    )

def model():
    return FlowDiT(latent_channels=4, width=32, depth=1, heads=4, patch_size=2, context_dim=12)

def save_state(path, source):
    torch.save({"model": source.state_dict()}, path)

def test_verified_loader_loads_weights_and_attaches_verified_identity(tmp_path):
    source = model()
    with torch.no_grad():
        for parameter in source.parameters():
            parameter.fill_(0.125)
    checkpoint = tmp_path / "model.pt"
    save_state(checkpoint, source)
    target = model()
    report = VerifiedCheckpointLoader().load_flow_dit(
        checkpoint, model=target, manifest=manifest_for(checkpoint)
    )
    assert report.model_id == "24k-flow-test"
    assert report.tensor_count == len(target.state_dict())
    assert target.checkpoint_sha256 == report.checkpoint_sha256
    for value in target.state_dict().values():
        assert torch.all(value == 0.125)

def test_rejects_hash_mismatch_before_loading(tmp_path):
    checkpoint = tmp_path / "model.pt"
    save_state(checkpoint, model())
    target = model()
    with pytest.raises(PermissionError, match="checksum"):
        VerifiedCheckpointLoader().load_flow_dit(
            checkpoint, model=target,
            manifest=manifest_for(checkpoint, digest="0" * 64),
        )
    assert target.checkpoint_sha256 is None

def test_rejects_wrong_architecture(tmp_path):
    checkpoint = tmp_path / "model.pt"
    save_state(checkpoint, model())
    target = model()
    target.architecture_id = "other-dit"
    with pytest.raises(ValueError, match="native 24k-flow-dit"):
        VerifiedCheckpointLoader().load_flow_dit(
            checkpoint, model=target, manifest=manifest_for(checkpoint)
        )

def test_rejects_missing_or_unexpected_state_keys(tmp_path):
    checkpoint = tmp_path / "bad.pt"
    torch.save({"model": {"not_a_real_weight": torch.ones(1)}}, checkpoint)
    with pytest.raises(ValueError, match="state keys mismatch"):
        VerifiedCheckpointLoader().load_flow_dit(
            checkpoint, model=model(), manifest=manifest_for(checkpoint)
        )

def test_rejects_shape_mismatch(tmp_path):
    target = model()
    state = target.state_dict()
    key = next(iter(state))
    state[key] = torch.zeros(1)
    checkpoint = tmp_path / "bad-shape.pt"
    torch.save({"model": state}, checkpoint)
    with pytest.raises(ValueError, match="shape mismatch"):
        VerifiedCheckpointLoader().load_flow_dit(
            checkpoint, model=model(), manifest=manifest_for(checkpoint)
        )

def test_rejects_nan_weights(tmp_path):
    target = model()
    state = target.state_dict()
    key = next(name for name, value in state.items() if value.is_floating_point())
    state[key] = torch.full_like(state[key], float("nan"))
    checkpoint = tmp_path / "nan.pt"
    torch.save({"model": state}, checkpoint)
    with pytest.raises(ValueError, match="NaN or infinity"):
        VerifiedCheckpointLoader().load_flow_dit(
            checkpoint, model=model(), manifest=manifest_for(checkpoint)
        )

def test_rejects_unsafe_pickle_object(tmp_path):
    checkpoint = tmp_path / "unsafe.pt"
    torch.save({"model": {"unsafe": argparse.Namespace(value="not-a-tensor")}}, checkpoint)
    with pytest.raises((ValueError, PermissionError)):
        VerifiedCheckpointLoader().load_flow_dit(
            checkpoint, model=model(), manifest=manifest_for(checkpoint)
        )

def test_enforces_checkpoint_size_limit(tmp_path):
    checkpoint = tmp_path / "large.pt"
    save_state(checkpoint, model())
    with pytest.raises(ValueError, match="maximum size"):
        VerifiedCheckpointLoader(max_checkpoint_bytes=32).load_flow_dit(
            checkpoint, model=model(), manifest=manifest_for(checkpoint)
        )
