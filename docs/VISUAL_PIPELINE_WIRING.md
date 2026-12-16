# Visual conditioning pipeline wiring

The image pipeline and full-parameter training loop now forward the same named visual token streams (identity, pose, depth, edit) into Flow-DiT. Generation accepts optional visual_contexts and visual_masks; training batches may carry these under the same keys. Context tensors use [batch, tokens, configured_features], and masks use [batch, tokens].

This closes the previous wiring gap: the model branches are now reachable during both sampling and training. It does not create token features from raw photos, pose keypoints, depth maps or edit masks. Those modality-specific tokenizers/preprocessors remain the next engineering task. The visual branch weights are still randomly initialized until trained on compatible paired conditioning data.
