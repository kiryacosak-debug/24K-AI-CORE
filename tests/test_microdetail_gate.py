from dataclasses import dataclass

from core24k.evaluation.gates import hard_quality_gate


@dataclass(frozen=True)
class Report:
    accepted: bool


def test_microdetail_reports_are_optional_and_fail_closed_when_supplied():
    base = dict(identity_score=.95, anatomy_passed=True, prompt_score=.9)
    assert hard_quality_gate(**base).accepted
    assert hard_quality_gate(**base, microdetail_reports=(Report(True),)).accepted
    result = hard_quality_gate(**base, microdetail_reports=(Report(False),))
    assert not result.accepted
    assert "micro-detail quality validation failed" in result.hard_failures
