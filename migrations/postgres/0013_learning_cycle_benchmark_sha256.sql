-- Persist the exact held-out benchmark fingerprint used for cycle metrics.
BEGIN;
ALTER TABLE core_cognitive_learning_cycles
    ADD COLUMN IF NOT EXISTS benchmark_sha256 CHAR(64) NOT NULL
    DEFAULT '0000000000000000000000000000000000000000000000000000000000000000';
ALTER TABLE core_cognitive_learning_cycles
    ADD CONSTRAINT core_cognitive_learning_cycles_benchmark_sha256_check
    CHECK (benchmark_sha256 ~ '^[0-9a-f]{64}$');
COMMIT;
