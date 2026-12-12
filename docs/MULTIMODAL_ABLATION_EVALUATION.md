# Paired multimodal ablation evaluation

The native cognitive core can now be evaluated on the same held-out examples in four ways: text only, all supplied visual modalities together, and each modality independently. The report includes action accuracy, value MAE, and deltas relative to the text-only baseline. The evaluator runs without gradients, changes no model parameters, and restores the model's prior train/eval mode.

A positive or negative delta is an empirical result for the supplied dataset only. It does not establish general visual understanding; the evaluation must use independent, representative, rights-cleared examples and report the task distribution.
