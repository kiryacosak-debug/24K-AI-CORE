# 24K Adaptive Memory Planner

The planner is a CORE-owned admission policy inspired by public research on tiered
memory, grouped prefetch and asynchronous offload. It is not a copy of a serving
runtime and it does not execute transfers.

## Decision model

1. Reserve configurable fractions of reported free RAM and VRAM.
2. Prefer a fully resident GPU working set when weights, peak activations and
   workspace fit.
3. Consider grouped prefetch only when a group plus activations fits in VRAM,
   non-resident weights fit in host RAM, and measured transfer bandwidth predicts
   latency below the configured ceiling.
4. Use CPU execution only when the component explicitly declares CPU compatibility
   and its complete working set fits in RAM.
5. Otherwise reject admission. Disk capacity is reported by the snapshot but is
   not treated as RAM/VRAM; a future disk-backed cache needs a separate executor.

## Boundaries

- Hardware discovery is supplied by a platform probe; this module does not inspect
  serial numbers, call OS APIs, or collect device identity.
- A plan is an estimate based on a snapshot. The executor must re-check capacity
  immediately before allocation and handle allocation failure.
- Transfer bandwidth must be measured for the actual path. The planner never
  assumes that CPU/GPU offload is free or universally faster.
- This module is deterministic and has no optional runtime dependencies.
