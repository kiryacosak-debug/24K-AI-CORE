# Native multimodal cognitive experience dataset

The multimodal dataset joins each text/action/value example to one record of precomputed visual features. Supported branches are identity vectors/tokens, normalized pose keypoints, depth maps, and edit maps. The loader batches these with text and task labels using stable per-example IDs.

Every visual record must match the text example's source and license, have verified rights, contain exactly the configured modalities, and use batch-compatible tensor shapes. Missing, extra, unverified, dimension-mismatched, or provenance-mismatched records fail closed. The feature tensors are cloned to CPU float32 at ingestion.

This layer consumes precomputed features; it does not decode raw images, run a face detector, estimate pose, or generate depth maps. Those remain explicit upstream perception stages. It also does not establish that the dataset is large or diverse enough for general intelligence.
