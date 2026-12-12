# Integrated semantic induction cycle

The CognitiveCycle now exposes the existing conservative concept-induction engine. It accepts explicit relation observations and returns hypotheses only. It does not mutate semantic memory during induction.

A separate acceptance call delegates to CognitiveMemory, which requires existing concept nodes, exact label matches, an uncontested supported belief, and a specific supporting evidence ID before appending the semantic relation. Unverified observations do not count toward induction support. Contradictions remain visible and block automatic promotion.

This is bounded symbolic relation induction, not open-ended language understanding or autonomous fact discovery. It does not extract observations from raw text, images, or the web.
