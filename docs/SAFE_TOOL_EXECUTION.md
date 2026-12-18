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

This integration does not yet provide a separate process/container sandbox,
per-tool timeout/resource budget, or durable invocation audit store; do not
register untrusted or long-running handlers until those controls are added.
