-- Transactional outbox: job and notification commit atomically.
BEGIN;
CREATE TABLE IF NOT EXISTS core_outbox (
    outbox_id UUID PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    aggregate_type TEXT NOT NULL CHECK (aggregate_type = 'generation_job'),
    aggregate_id UUID NOT NULL REFERENCES core_generation_jobs(job_id) ON DELETE CASCADE,
    event_type TEXT NOT NULL,
    event_payload JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    available_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    published_at TIMESTAMPTZ,
    attempt_count INTEGER NOT NULL DEFAULT 0 CHECK (attempt_count >= 0),
    lease_owner TEXT,
    lease_token UUID,
    lease_expires_at TIMESTAMPTZ,
    last_error_code TEXT
);
CREATE INDEX IF NOT EXISTS core_outbox_pending_idx
    ON core_outbox (tenant_id, available_at, created_at) WHERE published_at IS NULL;
ALTER TABLE core_outbox ENABLE ROW LEVEL SECURITY;
ALTER TABLE core_outbox FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS core_outbox_tenant ON core_outbox;
CREATE POLICY core_outbox_tenant ON core_outbox FOR ALL
    USING (tenant_id = current_setting('app.tenant_id', true))
    WITH CHECK (tenant_id = current_setting('app.tenant_id', true));
COMMIT;
