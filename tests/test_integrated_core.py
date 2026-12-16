from pathlib import Path
import pytest
from core24k.conditioning.plan import Channel, Condition, ConditioningPlan
from core24k.data.catalog import DatasetCatalog
from core24k.editing.preservation import EditRegion, protected_pixel_mismatch
from core24k.evaluation.gates import hard_quality_gate
from core24k.memory.guarded import GuardedMemory, MemoryItem
from core24k.video.timeline import FrameSignal, evaluate_timeline

def test_conditioning_keeps_channels_separate():
    plan = ConditioningPlan((Condition(Channel.TEXT, "prompt"), Condition(Channel.FACE_IDENTITY, "face")))
    plan.validate()

def test_conditioning_rejects_duplicate_channel():
    plan = ConditioningPlan((Condition(Channel.TEXT, "a"), Condition(Channel.TEXT, "b")))
    with pytest.raises(ValueError): plan.validate()

def test_dataset_requires_rights_and_deduplicates(tmp_path: Path):
    p = tmp_path / "asset.bin"; p.write_bytes(b"synthetic-test")
    catalog = DatasetCatalog()
    with pytest.raises(PermissionError):
        catalog.add_file(p, source="test", license_id="unknown", rights_verified=False)
    catalog.add_file(p, source="test", license_id="CC0-1.0", rights_verified=True)
    with pytest.raises(ValueError):
        catalog.add_file(p, source="test", license_id="CC0-1.0", rights_verified=True)

def test_edit_preserves_pixels_outside_mask():
    region = EditRegion(2, 1, bytes([1, 0]))
    assert protected_pixel_mismatch(bytes([1,2,3,4,5,6]), bytes([9,9,9,4,5,6]), region) == 0
    assert protected_pixel_mismatch(bytes([1,2,3,4,5,6]), bytes([9,9,9,7,5,6]), region) == 1

def test_identity_memory_requires_gate():
    memory = GuardedMemory()
    item = MemoryItem("kara", "canonical-ref", "identity")
    with pytest.raises(PermissionError): memory.set_identity(item, validator_passed=False)
    memory.set_identity(item, validator_passed=True)
    assert memory.get_identity("kara") == item

def test_video_timeline_flags_identity_drift():
    report = evaluate_timeline((FrameSignal(0,.95,.9,.1,.2), FrameSignal(1,.5,.9,.2,.3)))
    assert not report.accepted and report.identity_drift_frames == (1,)

def test_hard_gate_does_not_average_away_anatomy_failure():
    result = hard_quality_gate(identity_score=.99, anatomy_passed=False, prompt_score=.99)
    assert not result.accepted and "anatomy validation failed" in result.hard_failures


def test_body_pose_report_is_enforced_by_hard_quality_gate():
    from core24k.evaluation.body_pose import evaluate_body_pose
    from core24k.evaluation.gates import hard_quality_gate

    reference = [
        (.50,.08,.99),(.48,.07,.99),(.52,.07,.99),(.46,.08,.99),(.54,.08,.99),
        (.40,.25,.99),(.60,.25,.99),(.34,.42,.99),(.66,.42,.99),(.30,.58,.99),
        (.70,.58,.99),(.44,.55,.99),(.56,.55,.99),(.43,.74,.99),(.57,.74,.99),
        (.42,.94,.99),(.58,.94,.99),
    ]
    altered = list(reference)
    altered[9] = (.12,.72,.99)
    report = evaluate_body_pose(reference, altered)
    result = hard_quality_gate(identity_score=.99, anatomy_passed=True,
                               prompt_score=.99, body_pose=report)
    assert not result.accepted
    assert "body pose validation failed" in result.hard_failures


def test_hand_pose_report_is_enforced_by_hard_quality_gate():
    from core24k.pose.hand import evaluate_hand_pose

    points = [
        (.50,.80),(.42,.75),(.38,.68),(.34,.62),(.30,.56),
        (.43,.60),(.42,.48),(.41,.37),(.40,.27),(.50,.58),
        (.50,.45),(.50,.32),(.50,.19),(.57,.60),(.59,.48),
        (.61,.37),(.63,.28),(.64,.64),(.68,.55),(.71,.47),(.74,.40),
    ]
    reference = [(x,y,.99) for x,y in points]
    altered = list(reference)
    altered[8] = (.22,.20,.99)
    report = evaluate_hand_pose(reference, altered)
    result = hard_quality_gate(identity_score=.99, anatomy_passed=True,
                               prompt_score=.99, hand_reports=(report,))
    assert not result.accepted
    assert "hand pose validation failed" in result.hard_failures
