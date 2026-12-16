from threading import Event

import pytest

from core24k.jobs.native_runtime import NativeWorkerProcess


class _Worker:
    def __init__(self):
        self.calls = 0

    def run_once(self, context, worker_id, *, now):
        self.calls += 1
        return None


def test_native_worker_process_polls_until_stopped() -> None:
    worker = _Worker()
    process = NativeWorkerProcess(
        worker, context=object(), worker_id="worker-test", idle_poll_seconds=0.05,
    )
    process.stop()
    process.run_forever()
    assert worker.calls == 0


def test_native_worker_process_rejects_invalid_poll_interval() -> None:
    with pytest.raises(ValueError, match="idle_poll_seconds"):
        NativeWorkerProcess(
            _Worker(), context=object(), worker_id="worker-test",
            idle_poll_seconds=0,
        )
