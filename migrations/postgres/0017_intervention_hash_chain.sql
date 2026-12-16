ALTER TABLE core_learning_intervention_memory
    ADD COLUMN IF NOT EXISTS previous_event_sha256 CHAR(64) NOT NULL
        DEFAULT '0000000000000000000000000000000000000000000000000000000000000000'
        CHECK (previous_event_sha256 ~ '^[0-9a-f]{64}$'),
    ADD COLUMN IF NOT EXISTS event_sha256 CHAR(64) NOT NULL DEFAULT '';

CREATE UNIQUE INDEX IF NOT EXISTS core_learning_intervention_event_hash_unique
ON core_learning_intervention_memory (tenant_id, event_sha256)
WHERE event_sha256 <> '';
