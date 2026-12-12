# Plan execution observation and feedback

`PlanExecutionObserver` links a successful symbolic plan to an externally
observed final state. It records a prediction in the existing append-only
`LearningLedger`, then records one canonical outcome.

- Success is judged by whether the final symbolic state satisfies the plan's
  declared goals, not whether the exact suggested action sequence was followed.
- The observed action sequence is retained for comparison and diagnosis.
- Unverified observations remain `UNVERIFIED` and do not affect verified
  strategy performance.
- Verified outcomes require provenance through the existing feedback contract.
- One canonical outcome is allowed per plan.

The observer does not execute actions, authenticate the source itself, infer
why a plan failed, alter planner priorities, update model weights, or establish
that an external claim is true. The caller must provide an appropriately
authenticated execution trace and final state. This is outcome accounting,
not autonomous self-learning.
