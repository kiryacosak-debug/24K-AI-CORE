# Native paired visual-text alignment objective

The cognitive transformer now projects pooled visual context and the final text state into a shared normalized embedding space. For paired examples, it produces a batchwise similarity matrix. The optional symmetric contrastive objective trains each visual item to match its paired text and distinguish other texts in the same batch.

The objective is disabled by default; enable it with a positive alignment weight when training on paired, rights-cleared examples. It requires at least two pairs per batch. This learns alignment on the supplied data distribution; it does not by itself establish visual semantics or general intelligence. The model checkpoint architecture revision is incremented and records the complete visual configuration.
