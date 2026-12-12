import pytest
from core24k.video.timeline import FrameSignal, TemporalPolicy, evaluate_timeline
from core24k.memory.temporal import TemporalMemory, TemporalRecord

def test_temporal_report_accepts_stable_sequence():
    frames = [FrameSignal(0,.94,.91,.02,.10,.9,.03,.9,.04), FrameSignal(1,.92,.89,.03,.12,.88,.04,.86,.05)]
    report = evaluate_timeline(frames)
    assert report.accepted and not report.failures
    assert report.mean_landmark_jitter == pytest.approx(.035)

def test_temporal_report_rejects_multiple_drift_types():
    frames = [FrameSignal(0,.90,.90,.02,.1,.9,.02,.8,.03), FrameSignal(1,.50,.90,.02,.1,.3,.35,.2,.30)]
    report = evaluate_timeline(frames, policy=TemporalPolicy())
    assert not report.accepted
    assert report.identity_drift_frames == (1,)
    assert report.clothing_drift_frames == (1,)
    assert report.geometry_drift_frames == (1,)
    assert report.motion_drift_frames == (1,)

def test_temporal_signal_rejects_nan_and_invalid_scores():
    with pytest.raises(ValueError):
        FrameSignal(0,float("nan"),.9,0,0)
    with pytest.raises(ValueError):
        FrameSignal(0,.9,.9,0,0,motion_smoothness=1.2)

def test_temporal_memory_requires_gate_and_is_bounded():
    memory = TemporalMemory(capacity=2)
    first = TemporalRecord("s1","kara",0,9,"scene A","latent://a")
    with pytest.raises(PermissionError):
        memory.append(first, validator_passed=False)
    memory.append(first, validator_passed=True)
    memory.append(TemporalRecord("s2","kara",10,19,"scene B"), validator_passed=True)
    memory.append(TemporalRecord("s3","sierra",0,4,"scene C"), validator_passed=True)
    assert len(memory) == 2
    assert tuple(x.segment_id for x in memory.by_identity("kara")) == ("s2",)
    assert memory.recent(1)[0].segment_id == "s3"

def test_temporal_memory_rejects_overlapping_same_identity_segments():
    memory = TemporalMemory()
    memory.append(TemporalRecord("s1","kara",0,10,"A"), validator_passed=True)
    with pytest.raises(ValueError):
        memory.append(TemporalRecord("s2","kara",10,20,"B"), validator_passed=True)

def test_temporal_memory_checks_previous_segment_when_identities_interleave():
    memory = TemporalMemory()
    memory.append(TemporalRecord("s1","kara",0,10,"A"), validator_passed=True)
    memory.append(TemporalRecord("s2","sierra",0,10,"B"), validator_passed=True)
    with pytest.raises(ValueError):
        memory.append(TemporalRecord("s3","kara",10,20,"C"), validator_passed=True)
