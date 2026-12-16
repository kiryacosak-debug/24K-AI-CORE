# Native visual tokenizers

24K now has trainable tokenizers for four input types. Identity accepts precomputed reference features as [B,D] or [B,N,D]. Pose accepts normalized [B,K,3] coordinates (x,y,confidence), adds learned joint-position embeddings and masks low-confidence joints. Depth and edit accept [B,C,H,W] maps and convert them to compact patch tokens with a learned convolution.

These are feature tokenizers, not image detectors or estimators. A face/reference encoder must still produce identity features; a pose estimator must produce keypoints; a depth estimator and edit-mask builder must produce their maps. Their weights and licenses remain separate dependencies. Spatial maps must be divisible by the configured patch size. Tokenizer weights are part of the Flow-DiT model and are trained with the rest of the parameters.
