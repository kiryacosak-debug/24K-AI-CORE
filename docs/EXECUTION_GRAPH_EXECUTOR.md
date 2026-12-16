# CORE Execution Graph Executor

The execution graph compiler plans a dependency-ordered set of stages. This
executor now runs that plan through CORE-owned handlers.

## Guarantees

- Validates all required component handlers before starting work.
- Executes stages in compiled dependency order.
- Passes each handler only the outputs of its declared dependencies.
- Computes cache keys from the compiled stage fingerprint **and actual dependency
  output digests**. A changed upstream artifact therefore invalidates downstream
  cache entries.
- Supports explicit non-cacheable stages.
- Supports cooperative cancellation between stages.
- Preserves the original exception as the cause and identifies the failed stage.
- Rejects non-deterministic/unsupported artifact values rather than hashing repr()
  or object identity.

## Current limits

This first executor is sequential and synchronous. The included in-memory cache
is process-local and intended for tests/development. It does not allocate or move
GPU tensors, load model weights, provide distributed execution, enforce stage
timeouts, or persist artifacts. Those remain separate adapters and later
integration work. Model handlers must return deterministic named artifacts
(bytes, strings, finite numbers, sequences, or string-keyed mappings).

## API sketch

Register handlers by component ID and execute a compiled graph. Pass a tenant/data-scope namespace on every execution; the cache key is isolated by this namespace:

```python
executor = ExecutionGraphExecutor(
    {"text_encoder": encode_text, "image_backbone": denoise},
    cache=InMemoryStageCache(),
)
result = executor.execute(compiled_graph, cache_namespace="tenant-id")
image_bytes = result.outputs["final_image"]["png"]
```
