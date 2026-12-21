# Safe tool execution boundary

The `core24k.tools` package is a closed, server-registered tool runtime.
The model may propose a tool name and arguments, but it cannot create a new
tool, execute arbitrary code, invoke a shell, or bypass the registered handler.

Each `ToolSpec` declares:
- a stable name and version;
- required permission scopes;
- a risk class;
- a strict argument validator;
- a server-owned handler;
- whether explicit approval is required.

Only `READ_ONLY` tools may omit approval. Mutating and external tools are
rejected at registration unless approval is mandatory. At execution time,
`ScopedToolAuthorizer` resolves scopes from the verified principal through a
deployment-owned provider. Risky calls additionally require an approval token
validated by a deployment-owned verifier. The verifier must bind approval to
the authenticated principal, exact invocation ID, tool name, and arguments,
and enforce expiry and one-time use.

No tools are registered by default. A deployment must deliberately register
each reviewed capability and supply trusted scope and approval adapters.
The runtime does not provide generic HTTP, shell, filesystem, or browser
execution. Tool outputs must still be treated as untrusted data by the
cognitive system.


## Authenticated gateway route

When a `NativeCognitiveSystem` is injected into `create_app`, the gateway
also exposes `POST /v1/cognition/tools/execute`. It accepts an invocation ID,
registered tool name, arguments, and an optional approval token. The request
does not select its own permission scopes or tenant. The verified principal is
passed to the server-side scope provider and approval verifier before the
registered handler is called.

The route returns only after the handler completes. Tool handlers should return
JSON-serializable values and must independently enforce any resource-specific
tenant boundaries. The gateway never auto-registers tools.

## Gateway integration

The authenticated gateway exposes `POST /v1/cognition/tools/execute`.
Requests contain an invocation ID, registered tool name, typed argument
object, and optional one-use approval token. The route constructs a
`ToolInvocation` and calls `NativeCognitiveSystem.execute_tool`; the system
delegates to the injected closed-registry `ToolExecutor`.

No tool is registered by default. A deployment must inject a server-owned
executor with trusted scope resolution and approval verification. Mutating
and external tools still require explicit approval. The gateway does not expose
shell commands, eval, dynamic imports, or arbitrary code execution.

Risky handlers execute through the deployment-owned Bubblewrap boundary with
per-tool timeout, CPU, memory, network and filesystem budgets. Invocation
metadata and payload digests are written to the append-only tenant-scoped
PostgreSQL audit ledger; raw arguments and results are not stored there.
These controls still depend on a correctly provisioned Linux host, migration
0034, migration 0041 and migration 0042, and database grants. No tool is
registered by default, and production readiness is not implied until the
operator supplies and reviews each server-owned handler and verifies sandbox
provisioning.


## Exact-argument approval contract

Approval issuance requires the exact JSON argument object that the user is
approving. The provider canonicalizes the object (sorted keys, compact UTF-8
JSON, finite numbers only) and stores only its SHA-256 digest beside the
one-use token hash. Verification recomputes the digest from the invocation
received by the executor and atomically consumes the token only when tenant,
principal, invocation ID, tool name, argument digest and expiry all match.

Migration 0042 adds this binding. Existing unbound tokens are marked consumed
during migration; they are not upgraded into approvals for unspecified
arguments. Approval tokens must be issued by a trusted server-side approval
flow, never by the model or by an untrusted client.


## Operator-owned registry loading

The built-in environment provider can load a closed registry from the trusted
`CORE_TOOL_REGISTRY_FACTORY=module:callable` deployment setting.
The factory is imported only during server composition and must return a
non-empty `ToolRegistry` containing reviewed `ToolSpec` objects. This setting
is not exposed to HTTP requests or model arguments. Risky handlers must be
importable module-level server functions so the isolated runner can resolve
them in its child process. The provider fails closed if migration 0042's
`arguments_sha256` column is absent.

## Authorization adapter output integrity

The authorization boundary accepts only exact boolean decisions. A custom
`ToolAuthorizer` must return a `ToolAuthorization` whose `allowed` and
`approved` fields are booleans (not truthy strings or integers), and whose
reason is a bounded string. The built-in scope provider contract likewise
requires a frozen set containing only bounded, non-empty scope strings.
Approval verifiers must return an exact boolean; truthy non-boolean values are
rejected rather than interpreted as approval.

These checks harden dependency-injection boundaries. They do not replace
correct tenant authorization, one-use token storage, durable audit provisioning
or operator review of registered handlers.


## Sandbox request and policy hardening
The sandbox worker now rejects unknown request fields and validates resource limits without coercing strings or booleans. Principal claims are passed through their original types for the auth models to validate. Bubblewrap execution rejects non-finite timeout values and bounds argument counts. The tool registry requires tuple-based unique scopes and exact approval booleans; executor argument/result byte ceilings cannot be configured above hard maxima, and malformed authorizer results are audited as denials.
