# Held-out cognitive capability metrics

The native multi-task pipeline now has a dedicated evaluator for labeled held-out tasks. It reports action-selection accuracy, per-action accuracy and support counts, value MAE, and value RMSE. It validates ontology/model compatibility and target ranges, performs no gradient updates, and restores the model's previous train/eval mode.

These metrics are required to assess whether training improved action selection or value prediction. They are not a general-intelligence score; evaluation must use independent task families and report the task distribution, sample counts, baseline, and hardware.
