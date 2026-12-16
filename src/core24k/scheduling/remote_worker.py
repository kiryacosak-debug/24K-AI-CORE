"""Execution loop for a remote CORE worker connected through the signed protocol."""
from __future__ import annotations

import re
import threading
from concurrent.futures import ThreadPoolExecutor
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Protocol

from core24k.scheduling.worker_client import RemoteWorkerClient
from core24k.scheduling.worker_protocol import LeaseCommand, WorkerHello


class RemoteExecutionFailure(RuntimeError):
    """Sanitized, policy-controlled execution failure returned to the scheduler."""

    def __init__(self, error_code: str, *, retryable: bool = True) -> None:
        if not re.fullmatch(r"[a-z0-9_.-]{1,96}", error_code):
            raise ValueError("error_code must be a sanitized identifier")
        self.error_code = error_code
        self.retryable = retryable
        super().__init__(error_code)


class RemoteTaskExecutor(Protocol):
    def execute(
        self, command: LeaseCommand, context: "RemoteWorkerExecutionContext",
    ) -> tuple[tuple[str, ...], Mapping[str, Any]]:
        """Execute one assigned task and return opaque result refs plus safe metadata."""
        ...


@dataclass(frozen=True)
class RemoteWorkerOutcome:
    request_id: str
    status: str
    error_code: str | None = None


class RemoteWorkerExecutionContext:
    """Lease-scoped progress and renewal interface passed into task executors."""

    def __init__(self, client: RemoteWorkerClient, command: LeaseCommand,
                 clock: Callable[[], float] = time.time) -> None:
        self.client = client
        self.command = command
        self.clock = clock
        self.last_progress = 0.0
        self.last_renewal_at = 0.0
        self.renewal_error: Exception | None = None
        self._renewal_stop = threading.Event()
        self._renewal_thread: threading.Thread | None = None
        self._heartbeat_lock = threading.Lock()

    def heartbeat(self, progress: float, detail_code: str = "running") -> None:
        with self._heartbeat_lock:
            if self.renewal_error is not None:
                raise RemoteExecutionFailure("lease_renewal_failed", retryable=True)
            self.client.renew(self.command, progress, detail_code)
            self.last_progress = progress
            self.last_renewal_at = self.clock()

    def start_renewal(self, interval_seconds: float) -> None:
        """Renew a long-running lease even when an executor has no progress callbacks."""
        if not 1 <= interval_seconds <= 120 or self._renewal_thread is not None:
            raise ValueError("invalid or duplicate lease renewal loop")
        self._renewal_stop.clear()

        def renew_until_stopped() -> None:
            while not self._renewal_stop.wait(interval_seconds):
                try:
                    self.heartbeat(self.last_progress, "running")
                except Exception as exc:
                    self.renewal_error = exc
                    self._renewal_stop.set()
                    return

        self._renewal_thread = threading.Thread(
            target=renew_until_stopped, name="24k-lease-renewal", daemon=True,
        )
        self._renewal_thread.start()

    def stop_renewal(self) -> None:
        self._renewal_stop.set()
        thread = self._renewal_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=5.0)
        self._renewal_thread = None

    def raise_if_lease_lost(self) -> None:
        if self.renewal_error is not None:
            raise RemoteExecutionFailure("lease_renewal_failed", retryable=True) from self.renewal_error


class RemoteWorkerProcess:
    """Poll assignments, execute them, and report fenced outcomes to CORE."""

    def __init__(
        self,
        client: RemoteWorkerClient,
        hello_provider: Callable[[], WorkerHello],
        executor: RemoteTaskExecutor,
        *,
        idle_poll_seconds: float = 1.0,
        heartbeat_interval_seconds: float = 20.0,
        lease_renewal_interval_seconds: float = 20.0,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not 0.05 <= idle_poll_seconds <= 60:
            raise ValueError("idle_poll_seconds must be between 0.05 and 60")
        if not 1 <= heartbeat_interval_seconds <= 300:
            raise ValueError("heartbeat_interval_seconds must be between 1 and 300")
        if not 1 <= lease_renewal_interval_seconds <= 120:
            raise ValueError("lease_renewal_interval_seconds must be between 1 and 120")
        self.client = client
        self.hello_provider = hello_provider
        self.executor = executor
        self.idle_poll_seconds = idle_poll_seconds
        self.heartbeat_interval_seconds = heartbeat_interval_seconds
        self.lease_renewal_interval_seconds = lease_renewal_interval_seconds
        self.clock = clock
        self.sleep = sleep
        self._stop = threading.Event()
        self._registered = False
        self._last_heartbeat = 0.0

    def stop(self) -> None:
        self._stop.set()

    def _heartbeat(self, *, register: bool = False) -> None:
        hello = self.hello_provider()
        if register or not self._registered:
            self.client.register(hello)
            self._registered = True
        else:
            self.client.heartbeat(hello)
        self._last_heartbeat = self.clock()

    def _execute_one(self, command: LeaseCommand) -> RemoteWorkerOutcome:
        context = RemoteWorkerExecutionContext(self.client, command, self.clock)
        try:
            self.client.accept(command)
            context.start_renewal(self.lease_renewal_interval_seconds)
            result_refs, metadata = self.executor.execute(command, context)
            context.stop_renewal()
            context.raise_if_lease_lost()
            self.client.complete(command, result_refs, metadata)
            return RemoteWorkerOutcome(command.request_id, "completed")
        except RemoteExecutionFailure as exc:
            context.stop_renewal()
            self.client.fail(command, exc.error_code, retryable=exc.retryable)
            return RemoteWorkerOutcome(command.request_id, "failed", exc.error_code)
        except Exception:
            context.stop_renewal()
            self.client.fail(command, "worker_execution_error", retryable=True)
            return RemoteWorkerOutcome(command.request_id, "failed", "worker_execution_error")

    def run_once(self) -> tuple[RemoteWorkerOutcome, ...]:
        commands = self.client.claim()
        if not commands:
            return ()
        max_workers = self.hello_provider().max_concurrent
        with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="24k-worker") as pool:
            futures = [pool.submit(self._execute_one, command) for command in commands]
            return tuple(future.result() for future in futures)

    def run_forever(self) -> None:
        """Register once, refresh capacity, then continuously claim and execute work."""
        if not self._registered:
            self._heartbeat(register=True)
        while not self._stop.is_set():
            now = self.clock()
            if now - self._last_heartbeat >= self.heartbeat_interval_seconds:
                self._heartbeat()
            outcomes = self.run_once()
            if not outcomes and not self._stop.is_set():
                self.sleep(self.idle_poll_seconds)
        if self._registered:
            self.client.drain()
            self._registered = False
