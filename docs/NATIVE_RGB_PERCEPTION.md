# Native RGB perception entry point

The cognitive transformer now accepts raw normalized RGB tensors through a native trainable patch tokenizer. RGB pixels are converted into learned patch embeddings with learned 2D-order positional slots and prepended to the shared causal cognitive sequence. Text tokens can attend to those visual patches, and the shared language, value, and action heads are conditioned on the same visual context.

This is an original randomly initialized patch-embedding front end, not a pretrained vision model and not a semantic detector. It can learn image features only through rights-cleared multimodal training data and appropriate objectives. Face identity extraction, pose estimation, depth estimation, segmentation, and high-level visual understanding are not solved by patchification alone.
