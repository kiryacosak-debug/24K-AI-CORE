-- Exactly-once idempotency ledger for durable associative-memory reinforcement.
BEGIN;

CREATE TABLE IF NOT EXISTS core_neural_memory_reinforcement_events (
    tenant_id TEXT NOT NULL,
    operation_id TEXT NOT NULL CHECK (length(operation_id) BETWEEN 1 AND 256),
    entry_id TEXT NOT NULL,
    amount BIGINT NOT NULL CHECK (amount > 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, operation_id),
    FOREIGN KEY (tenant_id, entry_id)
        REFERENCES core_neural_memories (tenant_id, entry_id) ON DELETE RESTRICT
);

CREATE INDEX IF NOT EXISTS core_neural_memory_reinforcement_events_entry_idx
    ON core_neural_memory_reinforcement_events (tenant_id, entry_id, created_at DESC);

CREATE OR REPLACE FUNCTION core_reject_neural_memory_reinforcement_event_mutation()
RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'core_neural_memory_reinforcement_events is append-only';
END;
$$;

DROP TRIGGER IF EXISTS core_neural_memory_reinforcement_events_immutable
    ON core_neural_memory_reinforcement_events;
CREATE TRIGGER core_neural_memory_reinforcement_events_immutable
    BEFORE UPDATE OR DELETE ON core_neural_memory_reinforcement_events
    FOR EACH ROW EXECUTE FUNCTION core_reject_neural_memory_reinforcement_event_mutation();

ALTER TABLE core_neural_memory_reinforcement_events ENABLE ROW LEVEL SECURITY;
ALTER TABLE core_neural_memory_reinforcement_events FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS core_neural_memory_reinforcement_events_tenant
    ON core_neural_memory_reinforcement_events;
CREATE POLICY core_neural_memory_reinforcement_events_tenant
    ON core_neural_memory_reinforcement_events
    FOR ALL
    USING (tenant_id = current_setting('app.tenant_id', true))
    WITH CHECK (tenant_id = current_setting('app.tenant_id', true));

COMMIT;
