"""Allowlisted, tenant-authorized tool execution; no dynamic code or shell access."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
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


class ToolExecutor:
    """Execute only registered tools after server-side tenant and approval checks."""

    def __init__(self, registry: ToolRegistry, authorizer: ToolAuthorizer) -> None:
        if not isinstance(registry, ToolRegistry):
            raise TypeError("registry must be a ToolRegistry")
        if not callable(getattr(authorizer, "authorize", None)):
            raise TypeError("authorizer must implement authorize()")
        self.registry = registry
        self.authorizer = authorizer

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
        result = spec.handler(context, validated)
        return ToolExecutionResult(
            invocation_id=invocation.invocation_id,
            tool_name=spec.name,
            tool_version=spec.version,
            result=result,
        )
