-- Durable, tenant-scoped cognitive learning run identities and fenced leases.
BEGIN;
CREATE TABLE IF NOT EXISTS core_learning_runs (
    tenant_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    context_ref TEXT NOT NULL,
    run_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending','running','retryable','succeeded','failed')),
    attempt INTEGER NOT NULL DEFAULT 0 CHECK (attempt >= 0),
    worker_id TEXT,
    lease_token TEXT,
    lease_until TIMESTAMPTZ,
    result_json JSONB,
    error_code TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, model_id, context_ref, run_id),
    CHECK (
      (status = 'running' AND worker_id IS NOT NULL AND lease_token IS NOT NULL AND lease_until IS NOT NULL)
      OR
      (status <> 'running' AND worker_id IS NULL AND lease_token IS NULL AND lease_until IS NULL)
    )
);
CREATE INDEX IF NOT EXISTS core_learning_runs_pending
    ON core_learning_runs (status, lease_until, updated_at);
ALTER TABLE core_learning_runs ENABLE ROW LEVEL SECURITY;
ALTER TABLE core_learning_runs FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS core_learning_runs_tenant ON core_learning_runs;
CREATE POLICY core_learning_runs_tenant ON core_learning_runs
    USING (tenant_id = current_setting('app.tenant_id', true))
    WITH CHECK (tenant_id = current_setting('app.tenant_id', true));
COMMIT;
