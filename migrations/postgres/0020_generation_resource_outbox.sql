-- PostgreSQL-backed resource dispatch outbox for generation jobs.
-- Relay connections must use a dedicated internal DB role with cross-tenant
-- access to this queue; web-facing credentials must never use that role.
BEGIN;
CREATE TABLE IF NOT EXISTS generation_resource_outbox (
    event_id UUID PRIMARY KEY,
    job_id UUID NOT NULL REFERENCES core_generation_jobs(job_id) ON DELETE CASCADE,
    tenant_id TEXT NOT NULL,
    payload JSONB NOT NULL,
    state TEXT NOT NULL DEFAULT 'pending'
        CHECK (state IN ('pending', 'dispatching', 'dispatched', 'dead')),
    attempts INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    available_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    lease_token UUID,
    lease_expires_at TIMESTAMPTZ,
    last_error TEXT,
    result_synced BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT generation_resource_outbox_job_unique UNIQUE (job_id)
);
CREATE INDEX IF NOT EXISTS generation_resource_outbox_claim_idx
    ON generation_resource_outbox (available_at, created_at, event_id)
    WHERE state IN ('pending', 'dispatching');
CREATE INDEX IF NOT EXISTS generation_resource_outbox_reconcile_idx
    ON generation_resource_outbox (updated_at, event_id)
    WHERE state = 'dispatched' AND result_synced = FALSE;
ALTER TABLE generation_resource_outbox ENABLE ROW LEVEL SECURITY;
ALTER TABLE generation_resource_outbox FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS generation_resource_outbox_tenant ON generation_resource_outbox;
CREATE POLICY generation_resource_outbox_tenant ON generation_resource_outbox
    FOR ALL USING (tenant_id = current_setting('app.tenant_id', true))
    WITH CHECK (tenant_id = current_setting('app.tenant_id', true));
COMMIT;
