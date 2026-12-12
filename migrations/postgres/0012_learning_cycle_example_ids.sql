-- Persist the exact experience IDs represented by each immutable learning cycle.
BEGIN;
ALTER TABLE core_cognitive_learning_cycles
    ADD COLUMN IF NOT EXISTS example_ids TEXT[] NOT NULL DEFAULT '{}';
COMMIT;
