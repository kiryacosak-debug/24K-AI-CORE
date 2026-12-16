ALTER TABLE core_learning_intervention_memory
    ADD COLUMN IF NOT EXISTS baseline_parameters JSONB NOT NULL DEFAULT '{}'::jsonb,
    ADD COLUMN IF NOT EXISTS protocol_sha256 CHAR(64) NOT NULL
        DEFAULT '0000000000000000000000000000000000000000000000000000000000000000'
        CHECK (protocol_sha256 ~ '^[0-9a-f]{64}$');

CREATE INDEX IF NOT EXISTS core_learning_intervention_protocol_lookup
ON core_learning_intervention_memory
(tenant_id, model_id, benchmark_sha256, protocol_sha256, created_at);
