import pytest

from core24k.contracts import GenerationRequest, TaskType
from core24k.engines.mock import MockEngine
from core24k.identity.reference_bank import IdentityReference, IdentityReferenceBank
from core24k.policy import LicensePolicy
from core24k.quality.pareto import dominates, pareto_front
from core24k.quality.types import CandidateScore
from core24k.runtime import RuntimeManager


class CpuProbe:
    def available_vram_mb(self): return 0
    def available_ram_mb(self): return 2048
    def device_type(self): return "cpu"


def test_mock_runtime_executes_without_claiming_image_output():
    result = RuntimeManager(LicensePolicy(), CpuProbe()).run(
        MockEngine(),
        GenerationRequest(task=TaskType.TEXT_TO_IMAGE, prompt="test"),
    )
    assert result.status == "mock_complete"
    assert result.artifacts == ()
    assert "No image was generated" in result.metadata["notice"]


def test_empty_prompt_is_rejected():
    with pytest.raises(ValueError):
        GenerationRequest(task=TaskType.TEXT_TO_IMAGE, prompt=" ").validate()


def test_identity_reference_is_immutable():
    bank = IdentityReferenceBank()
    bank.add(IdentityReference("ref-1", "kara", "private://ref-1"))
    with pytest.raises(ValueError):
        bank.add(IdentityReference("ref-1", "kara", "private://changed"))
    with pytest.raises(PermissionError):
        bank.accept_generated_reference("ref-1")


def test_pareto_front_keeps_non_dominated_candidates():
    a = CandidateScore("a", .9, .8, .8, .7, .8)
    b = CandidateScore("b", .8, .9, .8, .7, .8)
    c = CandidateScore("c", .7, .7, .7, .6, .7)
    assert dominates(a, c)
    assert {x.candidate_id for x in pareto_front((a, b, c))} == {"a", "b"}
