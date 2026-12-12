# Verified correction learning and retention replay

The correction replay experiment fine-tunes a private copy of the native cognitive model, then compares baseline and updated model on the same untouched test benchmark.

## Retention rehearsal

Callers may provide retention examples as rights-cleared TextExample records from the training partition and set retention_replay_ratio (0 to less than 1). The experiment validates provenance, rights, content hashes, and overlap with correction examples. It deterministically cycles the retention set to reach the requested approximate share of training examples. Each epoch reports correction count, replay count, and actual replay ratio.

The held-out retention benchmark is separate: it measures whether earlier capabilities survive the update. Training rehearsal examples and held-out retention cases must be sourced and split before the experiment; the API cannot prove a caller has not mislabeled test data as training data.

This is a first rehearsal mechanism, not a guarantee against catastrophic forgetting. It requires a real, rights-cleared retention corpus and actual training runs. No training has been performed by adding this code.
