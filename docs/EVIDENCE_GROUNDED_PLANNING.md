# Evidence-grounded symbolic planning

`EvidenceGroundedPlanner` composes the belief ledger, conservative belief
projection, and bounded symbolic planner into one native path.

- Caller declares the known proposition vocabulary, goal propositions, and
  deterministic action operators.
- Only propositions assessed as uncontested supported and meeting the
  configured confidence floor are projected into the initial world state.
- Unknown, refuted, contested, and low-confidence beliefs are excluded with
  explicit reasons.
- The planner searches only within configured expansion and depth limits.
- The returned `GroundedPlan` includes the complete projection, planner
  result, requested goals, and goals that were not initially supported.

Goals are allowed to be future states, but must be declared in the known
proposition vocabulary. The planner never treats an unsupported initial fact
as true. Actions are proposals only: this layer does not execute them, observe
their real-world effects, or update model weights. Search is deterministic
breadth-first search; action costs are not yet used for optimal-cost planning.
