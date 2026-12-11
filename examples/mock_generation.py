from core24k.contracts import GenerationRequest, TaskType
from core24k.engines.mock import MockEngine
from core24k.policy import LicensePolicy
from core24k.runtime import RuntimeManager


class CpuProbe:
    def available_vram_mb(self) -> int:
        return 0

    def available_ram_mb(self) -> int:
        return 1024

    def device_type(self) -> str:
        return "cpu"


if __name__ == "__main__":
    engine = MockEngine()
    runtime = RuntimeManager(LicensePolicy(), CpuProbe())
    request = GenerationRequest(task=TaskType.TEXT_TO_IMAGE, prompt="A gold-lit studio portrait")
    result = runtime.run(engine, request)
    print(result)
