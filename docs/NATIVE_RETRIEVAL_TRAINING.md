# Native retrieval training runner

`core24k.training.native_retrieval_runner.train_native_retrieval` composes rights-validated dense contrastive batches and optional reranker batches into bounded epochs. It rejects duplicate training IDs, train/evaluation record overlap, invalid optimizer/model combinations, unbounded epoch counts and non-finite losses. It restores the best in-memory state by combined training loss and returns deterministic state digests and per-epoch losses.

The runner deliberately does not write a checkpoint, sign a promotion report, or set runtime readiness. The operator must persist the resulting state through the approved checkpoint pipeline, perform independent held-out ranking evaluation with `evaluate_native_retrieval`, review the report, and promote the artifact before injecting it into tenant retrieval services. Training data must be prepared with the provenance-aware batch builders. No datasets, trained weights or production services are included here.


## Retrieval checkpoint persistence and approval

`core24k.memory.native_retrieval_checkpoint` now provides atomic persistence for the dense encoder and optional independent reranker. The artifact records exact architecture metadata, tokenizer identity, distinct training/evaluation dataset IDs, consent/provenance references, an independently generated evaluation-report digest, and an explicit quality-gate result. Loading uses PyTorch's restricted `weights_only` path, validates every tensor key/shape/dtype/finiteness and the combined state digest, then requires a trusted approval-verifier callback before strict model loading.

The metadata must explicitly set `reranker_included` to match the artifact. The approval callback is the deployment trust boundary; this source module does not create Ed25519 signatures, attest dataset rights, certify the evaluation, or promote a model by itself. A trained artifact, signed operator approval, independent report, and tenant-bound provider injection remain deployment/operator inputs. No tests, CI, merge or deployment were run.
