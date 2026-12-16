# Native symbolic expert demonstrations

The 24K symbolic planner can now produce traceable supervised action/value examples for the native cognitive Transformer. Each task is supplied explicitly with a world state, goal, action operators, source, license, and rights verification. The builder asks the native bounded planner for a solution, then records each intermediate state with its chosen action and a deterministic remaining-distance value target. A terminal STOP example is emitted only after the declared goal is reached.

No external language model or API supplies the demonstrations. The source and license of each task are preserved. Tasks remain grouped so train/validation/test splits can keep each task's trajectory together. Unsolvable tasks, unknown action labels, and unverified rights fail closed.

These are planner-generated synthetic demonstrations. They can test the data and training pipeline and teach the neural policy to imitate the symbolic planner on this task distribution. They do not prove general reasoning, broad world knowledge, or useful language capability. Independent held-out task families and real rights-cleared experience are still required.
