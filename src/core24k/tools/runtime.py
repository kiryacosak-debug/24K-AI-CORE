"""Allowlisted, tenant-authorized tool execution; no dynamic code or shell access."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import secrets
import json
from enum import Enum
import math
from typing import Any, Callable, Mapping, Protocol

from core24k.auth.session import PrincipalContext


class ToolRisk(str, Enum):
    READ_ONLY = "read_only"
    MUTATING = "mutating"
    EXTERNAL = "external"


@dataclass(frozen=True)
class ToolSpec:
    """A server-registered capability with an explicit argument and execution contract."""

    name: str
    version: str
    required_scopes: tuple[str, ...]
    risk: ToolRisk
    validate_arguments: Callable[[Mapping[str, Any]], Mapping[str, Any]]
    handler: Callable[[PrincipalContext, Mapping[str, Any]], Any]
    approval_required: bool = False
    timeout_seconds: float = 5.0
    max_memory_mb: int = 256
    max_cpu_seconds: int = 5
    allow_network: bool = False
    allow_filesystem: bool = False
    validate_result: Callable[[Any], Any] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip() or len(self.name) > 128 or "/" in self.name:
            raise ValueError("tool name must be a bounded non-empty simple identifier")
        if not isinstance(self.version, str) or not self.version.strip() or len(self.version) > 64:
            raise ValueError("tool version must be non-empty and at most 64 characters")
        if not isinstance(self.required_scopes, tuple) or not self.required_scopes or any(
            not isinstance(item, str) or not item.strip() or len(item) > 128
            for item in self.required_scopes
        ):
            raise ValueError("each tool must declare bounded non-empty permission scopes")
        if len(set(self.required_scopes)) != len(self.required_scopes):
            raise ValueError("tool permission scopes must be unique")
        if type(self.approval_required) is not bool:
            raise ValueError("approval_required must be boolean")
        if not isinstance(self.risk, ToolRisk):
            raise TypeError("risk must be a ToolRisk")
        if not callable(self.validate_arguments) or not callable(self.handler):
            raise TypeError("tool argument validator and handler must be callable")
        if self.validate_result is not None and not callable(self.validate_result):
            raise TypeError("validate_result must be callable when configured")
        if self.risk is not ToolRisk.READ_ONLY and self.validate_result is None:
            raise ValueError("mutating and external tools require an explicit result validator")
        if isinstance(self.timeout_seconds, bool) or not isinstance(self.timeout_seconds, (int, float)):
            raise ValueError("timeout_seconds must be a finite number in (0, 300]")
        if not math.isfinite(float(self.timeout_seconds)) or not 0 < float(self.timeout_seconds) <= 300:
            raise ValueError("timeout_seconds must be a finite number in (0, 300]")
        if type(self.max_memory_mb) is not int or not 16 <= self.max_memory_mb <= 4096:
            raise ValueError("max_memory_mb must be an integer in [16, 4096]")
        if type(self.max_cpu_seconds) is not int or not 1 <= self.max_cpu_seconds <= 300:
            raise ValueError("max_cpu_seconds must be an integer in [1, 300]")
        if type(self.allow_network) is not bool or type(self.allow_filesystem) is not bool:
            raise ValueError("network and filesystem permissions must be booleans")
        if self.risk is not ToolRisk.READ_ONLY and not self.approval_required:
            raise ValueError("mutating and external tools require explicit approval")


@dataclass(frozen=True)
class ToolInvocation:
    invocation_id: str
    tool_name: str
    arguments: Mapping[str, Any]

    def __post_init__(self) -> None:
        if (
            not isinstance(self.invocation_id, str) or not self.invocation_id.strip()
            or len(self.invocation_id) > 128
            or not isinstance(self.tool_name, str) or not self.tool_name.strip()
            or len(self.tool_name) > 128
        ):
            raise ValueError("invocation_id and tool_name must be non-empty and at most 128 characters")
        if not isinstance(self.arguments, dict):
            raise TypeError("tool arguments must be a JSON object")


@dataclass(frozen=True)
class ToolAuthorization:
    allowed: bool
    approved: bool
    reason: str = ""

    def __post_init__(self) -> None:
        if type(self.allowed) is not bool or type(self.approved) is not bool:
            raise TypeError("authorization decisions must be exact booleans")
        if not isinstance(self.reason, str) or len(self.reason) > 512:
            raise ValueError("authorization reason must be a string of at most 512 characters")


class ToolAuthorizer(Protocol):
    """Deployment-owned permission/approval adapter; never trust request claims."""

    def authorize(
        self,
        *,
        context: PrincipalContext,
        invocation: ToolInvocation,
        spec: ToolSpec,
        approval_token: str | None,
    ) -> ToolAuthorization:
        ...


class ToolScopeProvider(Protocol):
    """Resolve permissions from trusted server-side identity/tenant state."""
    def scopes_for(self, context: PrincipalContext) -> frozenset[str]: ...


class ApprovalVerifier(Protocol):
    """Verify a one-use, invocation-bound approval issued outside the model."""
    def verify(
        self, *, context: PrincipalContext, invocation: ToolInvocation, token: str,
    ) -> bool: ...


class ScopedToolAuthorizer:
    """Enforce declared scopes and verify explicit approvals for risky operations."""

    def __init__(
        self,
        scope_provider: ToolScopeProvider,
        approval_verifier: ApprovalVerifier | None = None,
    ) -> None:
        if not callable(getattr(scope_provider, "scopes_for", None)):
            raise TypeError("scope_provider must implement scopes_for()")
        if approval_verifier is not None and not callable(
            getattr(approval_verifier, "verify", None)
        ):
            raise TypeError("approval_verifier must implement verify()")
        self.scope_provider = scope_provider
        self.approval_verifier = approval_verifier

    def authorize(
        self,
        *,
        context: PrincipalContext,
        invocation: ToolInvocation,
        spec: ToolSpec,
        approval_token: str | None,
    ) -> ToolAuthorization:
        granted = self.scope_provider.scopes_for(context)
        if not isinstance(granted, frozenset) or any(
            not isinstance(scope, str) or not scope.strip() or len(scope) > 128
            for scope in granted
        ):
            raise TypeError("scope provider must return a frozenset of bounded scope strings")
        missing = set(spec.required_scopes) - granted
        if missing:
            return ToolAuthorization(
                False, False, "missing required scopes: " + ", ".join(sorted(missing)),
            )
        if not spec.approval_required:
            return ToolAuthorization(True, True)
        if not approval_token or self.approval_verifier is None:
            return ToolAuthorization(False, False, "verified explicit approval is required")
        approved = self.approval_verifier.verify(
            context=context, invocation=invocation, token=approval_token,
        )
        if type(approved) is not bool:
            raise TypeError("approval verifier must return an exact boolean")
        return ToolAuthorization(
            approved, approved,
            "" if approved else "approval token is invalid, expired, or not bound to this invocation",
        )


class ToolRegistry:
    """Closed registry: tools exist only after explicit server-side registration."""

    def __init__(self) -> None:
        self._specs: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if not isinstance(spec, ToolSpec):
            raise TypeError("spec must be a ToolSpec")
        if spec.name in self._specs:
            raise ValueError(f"tool already registered: {spec.name}")
        self._specs[spec.name] = spec

    def get(self, name: str) -> ToolSpec:
        try:
            return self._specs[name]
        except KeyError as exc:
            raise LookupError(f"tool is not allowlisted: {name}") from exc

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._specs))


@dataclass(frozen=True)
class ToolExecutionResult:
    invocation_id: str
    tool_name: str
    tool_version: str
    result: Any
    result_untrusted: bool = True


@dataclass(frozen=True)
class ToolAuditEvent:
    """Append-only audit event; payloads are represented only by SHA-256 digests."""

    event_id: str
    invocation_id: str
    tool_name: str
    tool_version: str
    risk: str
    phase: str
    occurred_at: datetime
    arguments_sha256: str
    result_sha256: str | None = None
    reason_code: str | None = None

    def __post_init__(self) -> None:
        for name, maximum in (
            ("event_id", 128), ("invocation_id", 128), ("tool_name", 128),
            ("tool_version", 64), ("risk", 32), ("phase", 32),
            ("arguments_sha256", 64),
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip() or len(value) > maximum:
                raise ValueError(f"{name} must be a bounded non-empty string")
        if self.phase not in {"started", "denied", "succeeded", "failed"}:
            raise ValueError("invalid tool audit phase")
        if self.risk not in {item.value for item in ToolRisk}:
            raise ValueError("invalid tool audit risk")
        if not isinstance(self.occurred_at, datetime) or self.occurred_at.tzinfo is None:
            raise ValueError("occurred_at must be timezone-aware")
        if (
            len(self.arguments_sha256) != 64
            or any(char not in "0123456789abcdef" for char in self.arguments_sha256)
        ):
            raise ValueError("arguments_sha256 must be a lowercase SHA-256 digest")
        if self.result_sha256 is not None and (
            not isinstance(self.result_sha256, str) or len(self.result_sha256) != 64
            or any(char not in "0123456789abcdef" for char in self.result_sha256)
        ):
            raise ValueError("result_sha256 must be a lowercase SHA-256 digest")
        if self.reason_code is not None and (
            not isinstance(self.reason_code, str) or len(self.reason_code) > 64
            or any(char not in "abcdefghijklmnopqrstuvwxyz0123456789_.-" for char in self.reason_code)
        ):
            raise ValueError("reason_code must be a bounded lowercase code")


class ToolAuditSink(Protocol):
    """Durable tenant-scoped append-only audit ledger."""

    def append(self, event: ToolAuditEvent, *, context: PrincipalContext) -> None:
        ...


class ToolExecutionBoundary(Protocol):
    """Deployment-owned isolated runner for risky handlers.

    Implementations must enforce the supplied hard timeout and resource limits,
    and must not expose host shell/process access unless separately allowlisted.
    """

    def execute(
        self,
        *,
        handler: Callable[[PrincipalContext, Mapping[str, Any]], Any],
        context: PrincipalContext,
        arguments: Mapping[str, Any],
        timeout_seconds: float,
        max_cpu_seconds: int,
        max_memory_mb: int,
        allow_network: bool,
        allow_filesystem: bool,
        max_result_bytes: int,
    ) -> Any:
        ...


class ToolExecutor:
    """Execute only registered tools after server-side tenant and approval checks."""

    def __init__(
        self,
        registry: ToolRegistry,
        authorizer: ToolAuthorizer,
        *,
        max_argument_bytes: int = 64 * 1024,
        max_result_bytes: int = 256 * 1024,
        execution_boundary: ToolExecutionBoundary | None = None,
        audit_sink: ToolAuditSink | None = None,
    ) -> None:
        if not isinstance(registry, ToolRegistry):
            raise TypeError("registry must be a ToolRegistry")
        if not callable(getattr(authorizer, "authorize", None)):
            raise TypeError("authorizer must implement authorize()")
        for name, value in (
            ("max_argument_bytes", max_argument_bytes),
            ("max_result_bytes", max_result_bytes),
        ):
            if type(value) is not int or not 1 <= value <= (1024 * 1024 if name == "max_argument_bytes" else 256 * 1024):
                raise ValueError(f"{name} exceeds the hard byte ceiling")
        self.registry = registry
        self.authorizer = authorizer
        self.max_argument_bytes = max_argument_bytes
        self.max_result_bytes = max_result_bytes
        if execution_boundary is not None and not callable(getattr(execution_boundary, "execute", None)):
            raise TypeError("execution_boundary must implement execute()")
        self.execution_boundary = execution_boundary
        if audit_sink is not None and not callable(getattr(audit_sink, "append", None)):
            raise TypeError("audit_sink must implement append()")
        self.audit_sink = audit_sink

    @staticmethod
    def _validate_json_tree(
        value: Any, *, label: str, require_object: bool = True,
        max_depth: int = 16, max_nodes: int = 10000,
        max_string_length: int = 8192,
    ) -> None:
        if require_object and not isinstance(value, dict):
            raise TypeError(f"{label} must be a JSON object")
        stack: list[tuple[Any, int]] = [(value, 0)]
        seen: set[int] = set()
        nodes = 0
        while stack:
            current, depth = stack.pop()
            nodes += 1
            if nodes > max_nodes or depth > max_depth:
                raise ValueError(f"{label} exceeds structural limits")
            if isinstance(current, dict):
                identity = id(current)
                if identity in seen:
                    raise ValueError(f"{label} contains a recursive or aliased object")
                seen.add(identity)
                for key, child in current.items():
                    if not isinstance(key, str) or not key or len(key) > 128:
                        raise ValueError(f"{label} contains an invalid object key")
                    stack.append((child, depth + 1))
            elif isinstance(current, list):
                identity = id(current)
                if identity in seen:
                    raise ValueError(f"{label} contains a recursive or aliased array")
                seen.add(identity)
                for child in current:
                    stack.append((child, depth + 1))
            elif isinstance(current, str):
                if len(current) > max_string_length:
                    raise ValueError(f"{label} contains an oversized string")
            elif isinstance(current, bool) or current is None:
                continue
            elif isinstance(current, int):
                if current.bit_length() > 256:
                    raise ValueError(f"{label} contains an oversized integer")
            elif isinstance(current, float):
                if not math.isfinite(current):
                    raise ValueError(f"{label} contains a non-finite number")
            else:
                raise TypeError(f"{label} contains a non-JSON value")

    @staticmethod
    def _json_size(value: Any, *, label: str) -> int:
        try:
            encoded = json.dumps(
                value, ensure_ascii=False, allow_nan=False,
                sort_keys=True, separators=(",", ":"),
            ).encode("utf-8")
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{label} must contain finite JSON-compatible values") from exc
        return len(encoded)

    def _audit(
        self, *, invocation: ToolInvocation, spec: ToolSpec | None,
        context: PrincipalContext, phase: str, arguments_sha256: str,
        result_sha256: str | None = None, reason_code: str | None = None,
    ) -> None:
        if self.audit_sink is None:
            raise RuntimeError("durable tenant-scoped tool audit sink is not configured")
        self.audit_sink.append(
            ToolAuditEvent(
                event_id=secrets.token_urlsafe(24),
                invocation_id=invocation.invocation_id,
                tool_name=spec.name if spec is not None else invocation.tool_name,
                tool_version=spec.version if spec is not None else "unknown",
                risk=spec.risk.value if spec is not None else ToolRisk.READ_ONLY.value,
                phase=phase, occurred_at=datetime.now(timezone.utc),
                arguments_sha256=arguments_sha256,
                result_sha256=result_sha256, reason_code=reason_code,
            ),
            context=context,
        )

    def execute(
        self, invocation: ToolInvocation, *, context: PrincipalContext,
        approval_token: str | None = None,
    ) -> ToolExecutionResult:
        if not isinstance(invocation, ToolInvocation):
            raise TypeError("invocation must be a ToolInvocation")
        if not isinstance(context, PrincipalContext):
            raise TypeError("authenticated PrincipalContext is required")
        if self.audit_sink is None:
            raise RuntimeError("durable tenant-scoped tool audit sink is not configured")
        self._validate_json_tree(invocation.arguments, label="tool arguments")
        raw_size = self._json_size(invocation.arguments, label="tool arguments")
        if raw_size > self.max_argument_bytes:
            raise ValueError("tool arguments exceed the configured size limit")
        arguments_sha256 = hashlib.sha256(
            json.dumps(invocation.arguments, ensure_ascii=False, allow_nan=False,
                       sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        try:
            spec = self.registry.get(invocation.tool_name)
        except LookupError:
            self._audit(
                invocation=invocation, spec=None, context=context, phase="denied",
                arguments_sha256=arguments_sha256, reason_code="tool_not_allowlisted",
            )
            raise
        try:
            authorization = self.authorizer.authorize(
                context=context, invocation=invocation, spec=spec,
                approval_token=approval_token,
            )
        except Exception:
            self._audit(
                invocation=invocation, spec=spec, context=context, phase="denied",
                arguments_sha256=arguments_sha256, reason_code="authorization_error",
            )
            raise
        if not isinstance(authorization, ToolAuthorization):
            self._audit(invocation=invocation, spec=spec, context=context, phase="denied", arguments_sha256=arguments_sha256, reason_code="invalid_authorization_result")
            raise TypeError("authorizer must return ToolAuthorization")
        if not authorization.allowed or (spec.approval_required and not authorization.approved):
            self._audit(
                invocation=invocation, spec=spec, context=context, phase="denied",
                arguments_sha256=arguments_sha256, reason_code="authorization_denied",
            )
            raise PermissionError(authorization.reason or "tool permission denied")
        try:
            validated = spec.validate_arguments(invocation.arguments)
        except Exception:
            self._audit(
                invocation=invocation, spec=spec, context=context, phase="denied",
                arguments_sha256=arguments_sha256, reason_code="argument_validation_failed",
            )
            raise
        if not isinstance(validated, dict):
            self._audit(
                invocation=invocation, spec=spec, context=context, phase="denied",
                arguments_sha256=arguments_sha256, reason_code="argument_validation_failed",
            )
            raise TypeError("tool argument validator must return a mapping")
        try:
            self._validate_json_tree(validated, label="validated tool arguments")
            validated_size = self._json_size(validated, label="validated tool arguments")
        except ValueError:
            self._audit(
                invocation=invocation, spec=spec, context=context, phase="denied",
                arguments_sha256=arguments_sha256, reason_code="argument_validation_failed",
            )
            raise
        if validated_size > self.max_argument_bytes:
            self._audit(
                invocation=invocation, spec=spec, context=context, phase="denied",
                arguments_sha256=arguments_sha256, reason_code="argument_size_exceeded",
            )
            raise ValueError("validated tool arguments exceed the configured size limit")
        validated_digest = hashlib.sha256(
            json.dumps(validated, ensure_ascii=False, allow_nan=False,
                       sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        self._audit(
            invocation=invocation, spec=spec, context=context, phase="started",
            arguments_sha256=validated_digest,
        )
        try:
            if spec.risk is ToolRisk.READ_ONLY:
                result = spec.handler(context, validated)
            else:
                if self.execution_boundary is None:
                    raise RuntimeError(
                        "mutating and external tools require a deployment-owned isolated execution boundary"
                    )
                result = self.execution_boundary.execute(
                    handler=spec.handler, context=context, arguments=validated,
                    timeout_seconds=float(spec.timeout_seconds),
                    max_cpu_seconds=spec.max_cpu_seconds,
                    max_memory_mb=spec.max_memory_mb,
                    allow_network=spec.allow_network,
                    allow_filesystem=spec.allow_filesystem,
                    max_result_bytes=self.max_result_bytes,
                )
            if spec.validate_result is not None:
                result = spec.validate_result(result)
            self._validate_json_tree(result, label="tool result", require_object=False)
            if self._json_size(result, label="tool result") > self.max_result_bytes:
                raise ValueError("tool result exceeds the configured size limit")
            result_digest = hashlib.sha256(
                json.dumps(result, ensure_ascii=False, allow_nan=False,
                           sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
        except Exception:
            self._audit(
                invocation=invocation, spec=spec, context=context, phase="failed",
                arguments_sha256=validated_digest, reason_code="execution_failed",
            )
            raise
        self._audit(
            invocation=invocation, spec=spec, context=context, phase="succeeded",
            arguments_sha256=validated_digest, result_sha256=result_digest,
        )
        return ToolExecutionResult(
            invocation_id=invocation.invocation_id, tool_name=spec.name,
            tool_version=spec.version, result=result,
        )
