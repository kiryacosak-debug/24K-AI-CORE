"""Restricted child-process entrypoint for BubblewrapToolExecutionBoundary."""
from __future__ import annotations

import importlib
import json
import resource
import sys
from contextlib import redirect_stdout
from io import StringIO
from typing import Any

from core24k.auth.session import PrincipalContext, TenantScope
from core24k.profiles.access import ProfilePrincipal


def _resolve_handler(module_name: str, qualified_name: str):
    if not module_name or not qualified_name or "<locals>" in qualified_name:
        raise ValueError("sandbox handler must be a module-level callable")
    value: Any = importlib.import_module(module_name)
    for part in qualified_name.split("."):
        value = getattr(value, part)
    if not callable(value):
        raise TypeError("sandbox handler is not callable")
    return value


def _limits(cpu_seconds: int, memory_mb: int, max_result_bytes: int) -> None:
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))
    memory = memory_mb * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    resource.setrlimit(resource.RLIMIT_FSIZE, (max_result_bytes, max_result_bytes))
    resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if hasattr(resource, "RLIMIT_NPROC"):
        resource.setrlimit(resource.RLIMIT_NPROC, (8, 8))


def main() -> int:
    try:
        request = json.loads(sys.stdin.buffer.read(1024 * 1024))
        if not isinstance(request, dict) or set(request) != {"handler_module", "handler_qualname", "context", "arguments", "max_cpu_seconds", "max_memory_mb", "max_result_bytes"}:
            raise ValueError("invalid sandbox request schema")
        if not isinstance(request["context"], dict) or not isinstance(request["arguments"], dict):
            raise ValueError("invalid sandbox context or arguments")
        if len(request["arguments"]) > 256:
            raise ValueError("sandbox argument count exceeds limit")
        cpu_seconds = request["max_cpu_seconds"]
        memory_mb = request["max_memory_mb"]
        max_result_bytes = request["max_result_bytes"]
        if (type(cpu_seconds) is not int or not 1 <= cpu_seconds <= 300
                or type(memory_mb) is not int or not 16 <= memory_mb <= 4096
                or type(max_result_bytes) is not int or not 1 <= max_result_bytes <= 256 * 1024):
            raise ValueError("sandbox resource limits are invalid")
        _limits(cpu_seconds, memory_mb, max_result_bytes)
        identity = request["context"]
        context = PrincipalContext(
            principal=ProfilePrincipal(
                user_id=identity["user_id"],
                is_admin=identity["is_admin"],
            ),
            tenant=TenantScope(tenant_id=identity["tenant_id"]),
            issuer=identity["issuer"],
            audience=identity["audience"],
            expires_at=identity["expires_at"],
        )
        handler = _resolve_handler(
            str(request["handler_module"]), str(request["handler_qualname"]),
        )
        # Handler stdout is not allowed to corrupt the JSON result channel.
        with redirect_stdout(StringIO()):
            result = handler(context, request["arguments"])
        encoded = json.dumps(
            result, ensure_ascii=False, sort_keys=True,
            separators=(",", ":"), allow_nan=False,
        ).encode("utf-8")
        if len(encoded) > max_result_bytes:
            raise ValueError("sandbox result exceeds configured size")
        sys.stdout.buffer.write(encoded)
        sys.stdout.buffer.flush()
        return 0
    except BaseException:
        # Never disclose handler exception text, prompts, or local paths.
        sys.stdout.buffer.write(b'{"error_code":"sandbox_execution_failed"}')
        sys.stdout.buffer.flush()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
