# 24K Pareto Reward Selector

The selector ranks candidate outputs across independent objectives instead of collapsing all quality into one arbitrary weighted average. It supports maximize/minimize directions, nondominated fronts, NSGA-II crowding distance for diversity, deterministic tie-breaking, and hard-gate filtering before ranking.

This is the decision layer only. Identity similarity, anatomy validation, realism, prompt alignment, composition and temporal stability still need real evaluators with compatible weights and verified licenses. The selector cannot make a weak evaluator accurate, and a candidate failing a hard identity/anatomy gate is excluded before ranking.
