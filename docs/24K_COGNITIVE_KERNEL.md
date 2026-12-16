# 24K Cognitive Kernel — Stage 1: Explicit Symbolic Reasoning

## Purpose

24K AI CORE is intended to become an independent intelligence, not a client of an external language-model API. The cognitive kernel is therefore being developed as native source code inside this repository. This first stage implements a small, auditable symbolic reasoning substrate.

## What exists in this stage

- Explicit world states represented as validated fact sets.
- Action operators with preconditions, add effects, and delete effects.
- Deterministic breadth-first goal-directed planning.
- Search expansion and depth limits to prevent unbounded work.
- Traceable action identifiers and explicit failure reasons.
- Unit tests for state transitions, planning, invalid operators, and bounded search.

## What this is not

This planner is not a language model, does not understand natural language, does not learn from experience, and is not by itself general intelligence. It does not claim semantic understanding. It is a verifiable reasoning primitive that later cognitive components can call and inspect.

## Next native components

1. Typed perception observations and uncertainty-aware belief state.
2. Episodic and semantic memory with provenance and contradiction handling.
3. Goal formation, prioritization, and hierarchical task decomposition.
4. A deliberation cycle connecting observation → belief update → goal → plan → action → outcome.
5. Learning from evaluated outcomes without allowing unverified observations to rewrite trusted memory.
6. Native language and multimodal representation models, trained only when data, compute, and evaluation are available.

## Design constraints

- No external generation or reasoning API is a required runtime dependency.
- No imported third-party checkpoint is treated as 24K's own intelligence.
- Every plan must be bounded and auditable.
- Unknown information must remain unknown; the planner must not invent facts.
- The symbolic substrate and future learned neural components remain separately testable.
