"""Allowlisted, tenant-authorized tool execution; no dynamic code or shell access."""
from __future__ import annotations

from dataclasses import dataclass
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

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip() or "/" in self.name:
            raise ValueError("tool name must be a non-empty simple identifier")
        if not self.version or not self.version.strip():
            raise ValueError("tool version is required")
        if not self.required_scopes or any(not item.strip() for item in self.required_scopes):
            raise ValueError("each tool must declare at least one permission scope")
        if len(set(self.required_scopes)) != len(self.required_scopes):
            raise ValueError("tool permission scopes must be unique")
        if not isinstance(self.risk, ToolRisk):
            raise TypeError("risk must be a ToolRisk")
        if not callable(self.validate_arguments) or not callable(self.handler):
            raise TypeError("tool validator and handler must be callable")
        if isinstance(self.timeout_seconds, bool) or not isinstance(self.timeout_seconds, (int, float)):
            raise ValueError("timeout_seconds must be a finite number in (0, 300]")
        if not math.isfinite(float(self.timeout_seconds)) or not 0 < float(self.timeout_seconds) <= 300:
            raise ValueError("timeout_seconds must be a finite number in (0, 300]")
        if self.risk is not ToolRisk.READ_ONLY and not self.approval_required:
            raise ValueError("mutating and external tools require explicit approval")


@dataclass(frozen=True)
class ToolInvocation:
    invocation_id: str
    tool_name: str
    arguments: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not self.invocation_id.strip() or not self.tool_name.strip():
            raise ValueError("invocation_id and tool_name are required")
        if not isinstance(self.arguments, Mapping):
            raise TypeError("tool arguments must be a mapping")


@dataclass(frozen=True)
class ToolAuthorization:
    allowed: bool
    approved: bool
    reason: str = ""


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
        if not isinstance(granted, frozenset):
            raise TypeError("scope provider must return a frozenset of scopes")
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
        return ToolAuthorization(
            bool(approved), bool(approved),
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
    ) -> None:
        if not isinstance(registry, ToolRegistry):
            raise TypeError("registry must be a ToolRegistry")
        if not callable(getattr(authorizer, "authorize", None)):
            raise TypeError("authorizer must implement authorize()")
        for name, value in (
            ("max_argument_bytes", max_argument_bytes),
            ("max_result_bytes", max_result_bytes),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.registry = registry
        self.authorizer = authorizer
        self.max_argument_bytes = max_argument_bytes
        self.max_result_bytes = max_result_bytes
        if execution_boundary is not None and not callable(getattr(execution_boundary, "execute", None)):
            raise TypeError("execution_boundary must implement execute()")
        self.execution_boundary = execution_boundary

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

    def execute(
        self,
        invocation: ToolInvocation,
        *,
        context: PrincipalContext,
        approval_token: str | None = None,
    ) -> ToolExecutionResult:
        if not isinstance(invocation, ToolInvocation):
            raise TypeError("invocation must be a ToolInvocation")
        if not isinstance(context, PrincipalContext):
            raise TypeError("authenticated PrincipalContext is required")
        if self._json_size(invocation.arguments, label="tool arguments") > self.max_argument_bytes:
            raise ValueError("tool arguments exceed the configured size limit")
        spec = self.registry.get(invocation.tool_name)
        # Authorization derives permissions from the verified context, never request fields.
        authorization = self.authorizer.authorize(
            context=context,
            invocation=invocation,
            spec=spec,
            approval_token=approval_token,
        )
        if not isinstance(authorization, ToolAuthorization):
            raise TypeError("authorizer must return ToolAuthorization")
        if not authorization.allowed:
            raise PermissionError(authorization.reason or "tool permission denied")
        if spec.approval_required and not authorization.approved:
            raise PermissionError("explicit approval is required for this tool invocation")
        validated = spec.validate_arguments(invocation.arguments)
        if not isinstance(validated, Mapping):
            raise TypeError("tool argument validator must return a mapping")
        if self._json_size(validated, label="validated tool arguments") > self.max_argument_bytes:
            raise ValueError("validated tool arguments exceed the configured size limit")
        if spec.risk is ToolRisk.READ_ONLY:
            result = spec.handler(context, validated)
        else:
            if self.execution_boundary is None:
                raise RuntimeError(
                    "mutating and external tools require a deployment-owned isolated execution boundary"
                )
            result = self.execution_boundary.execute(
                handler=spec.handler,
                context=context,
                arguments=validated,
                timeout_seconds=float(spec.timeout_seconds),
                max_result_bytes=self.max_result_bytes,
            )
        if self._json_size(result, label="tool result") > self.max_result_bytes:
            raise ValueError("tool result exceeds the configured size limit")
        return ToolExecutionResult(
            invocation_id=invocation.invocation_id,
            tool_name=spec.name,
            tool_version=spec.version,
            result=result,
        )
