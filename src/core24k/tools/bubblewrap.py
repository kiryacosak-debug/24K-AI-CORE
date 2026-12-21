"""Linux Bubblewrap execution boundary for mutating/external tools.

Only module-level server-registered handlers can cross this boundary. The
child receives a minimal authenticated principal and JSON arguments, never the
web process environment or host credentials.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

from core24k.auth.session import PrincipalContext


class BubblewrapToolExecutionBoundary:
    """Execute trusted handlers in a namespace-isolated, resource-limited child."""

    def __init__(
        self,
        *,
        bubblewrap_path: str | None = None,
        python_executable: str | None = None,
        source_root: str | Path | None = None,
    ) -> None:
        if os.name != "posix" or not sys.platform.startswith("linux"):
            raise RuntimeError("Bubblewrap tool isolation is supported only on Linux")
        executable = bubblewrap_path or shutil.which("bwrap")
        if not executable:
            raise RuntimeError("bubblewrap is required before risky tools can be enabled")
        self._bubblewrap = executable
        self._python = python_executable or sys.executable
        self._source_root = Path(source_root or Path(__file__).resolve().parents[2]).resolve()
        if not Path(self._python).is_absolute() or not Path(self._python).is_file() or not self._source_root.is_dir():
            raise ValueError("sandbox Python executable or CORE source root is unavailable")

    @staticmethod
    def _handler_identity(handler: Any) -> tuple[str, str]:
        module = getattr(handler, "__module__", None)
        qualified_name = getattr(handler, "__qualname__", None)
        if (
            not isinstance(module, str) or not module
            or not isinstance(qualified_name, str) or not qualified_name
            or "<locals>" in qualified_name
            or getattr(handler, "__self__", None) is not None
        ):
            raise TypeError("sandbox handlers must be importable module-level functions")
        return module, qualified_name

    def _command(
        self, *, allow_network: bool, allow_filesystem: bool,
    ) -> list[str]:
        command = [
            self._bubblewrap,
            "--die-with-parent",
            "--new-session",
            "--unshare-user",
            "--unshare-pid",
            "--unshare-uts",
            "--unshare-ipc",
        ]
        if not allow_network:
            command.append("--unshare-net")
        command.extend(["--uid", "0", "--gid", "0", "--cap-drop", "ALL"])
        if Path("/usr").is_dir():
            command.extend(["--ro-bind", "/usr", "/usr"])
        for system_path in (Path("/lib"), Path("/lib64")):
            if system_path.exists() and not system_path.is_symlink():
                command.extend(["--ro-bind", str(system_path), str(system_path)])
        command.extend(["--dir", "/opt"])
        runtime_roots = sorted(
            {Path(sys.prefix), Path(sys.base_prefix)},
            key=lambda item: len(item.parts),
        )
        for runtime_root in runtime_roots:
            if runtime_root.exists() and not str(runtime_root).startswith("/usr"):
                for parent in reversed(runtime_root.parents):
                    if str(parent) not in {"/", "/usr", "/opt"}:
                        command.extend(["--dir", str(parent)])
                command.extend(["--ro-bind", str(runtime_root), str(runtime_root)])
        command.extend(["--ro-bind", str(self._source_root), "/opt/24k-core-src"])
        command.extend(["--proc", "/proc", "--dev", "/dev"])
        command.extend(["--dir", "/etc"])
        certs = Path("/etc/ssl/certs")
        if certs.is_dir():
            command.extend(["--dir", "/etc/ssl"])
            command.extend(["--ro-bind", str(certs), "/etc/ssl/certs"])
        if allow_network:
            for network_config in (
                Path("/etc/resolv.conf"), Path("/etc/hosts"),
                Path("/etc/nsswitch.conf"),
            ):
                if network_config.is_file():
                    command.extend([
                        "--ro-bind", str(network_config), str(network_config),
                    ])
        ld_cache = Path("/etc/ld.so.cache")
        if ld_cache.is_file():
            command.extend(["--ro-bind", str(ld_cache), "/etc/ld.so.cache"])
        command.extend(["--tmpfs", "/tmp"])
        command.extend(["--chmod", "1777" if allow_filesystem else "555", "/tmp"])
        command.extend(["--dir", "/workspace"])
        command.extend(["--chmod", "1777" if allow_filesystem else "555", "/workspace"])
        command.extend([
            "--chdir", "/workspace",
            "--clearenv",
            "--setenv", "PYTHONPATH", "/opt/24k-core-src",
            "--setenv", "PYTHONNOUSERSITE", "1",
            "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
            "--setenv", "HOME", "/nonexistent",
            "--setenv", "PATH", "/usr/bin",
            self._python, "-m", "core24k.tools.sandbox_worker",
        ])
        return command

    def execute(
        self,
        *,
        handler: Any,
        context: PrincipalContext,
        arguments: Mapping[str, Any],
        timeout_seconds: float,
        max_cpu_seconds: int,
        max_memory_mb: int,
        allow_network: bool,
        allow_filesystem: bool,
        max_result_bytes: int,
    ) -> Any:
        if not isinstance(context, PrincipalContext):
            raise TypeError("authenticated PrincipalContext is required")
        if not isinstance(arguments, Mapping) or len(arguments) > 256:
            raise TypeError("sandbox arguments must be a mapping with at most 256 entries")
        if not all(type(value) is bool for value in (allow_network, allow_filesystem)):
            raise TypeError("sandbox network/filesystem policies must be booleans")
        if (
            isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(float(timeout_seconds)) or not 0 < float(timeout_seconds) <= 300
            or type(max_cpu_seconds) is not int or not 1 <= max_cpu_seconds <= 300
            or type(max_memory_mb) is not int or not 16 <= max_memory_mb <= 4096
            or type(max_result_bytes) is not int or not 1 <= max_result_bytes <= 256 * 1024
        ):
            raise ValueError("sandbox resource limits are outside supported bounds")
        module, qualified_name = self._handler_identity(handler)
        request = {
            "handler_module": module,
            "handler_qualname": qualified_name,
            "context": {
                "user_id": context.principal.user_id,
                "is_admin": context.principal.is_admin,
                "tenant_id": context.tenant.tenant_id,
                "issuer": context.issuer,
                "audience": context.audience,
                "expires_at": context.expires_at,
            },
            "arguments": dict(arguments),
            "max_cpu_seconds": max_cpu_seconds,
            "max_memory_mb": max_memory_mb,
            "max_result_bytes": max_result_bytes,
        }
        encoded = json.dumps(
            request, ensure_ascii=False, sort_keys=True,
            separators=(",", ":"), allow_nan=False,
        ).encode("utf-8")
        if len(encoded) > 1024 * 1024:
            raise ValueError("sandbox request exceeds 1 MiB")
        process = subprocess.Popen(
            self._command(
                allow_network=allow_network,
                allow_filesystem=allow_filesystem,
            ),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            cwd="/",
            env={},
            close_fds=True,
        )
        try:
            stdout, _ = process.communicate(
                input=encoded, timeout=float(timeout_seconds),
            )
        except subprocess.TimeoutExpired as exc:
            process.kill()
            process.communicate()
            raise TimeoutError("sandboxed tool exceeded its hard timeout") from exc
        if process.returncode != 0:
            raise RuntimeError("sandboxed tool execution failed")
        if len(stdout) > max_result_bytes:
            raise ValueError("sandboxed tool result exceeds configured size")
        try:
            return json.loads(stdout)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("sandboxed tool returned invalid JSON") from exc
