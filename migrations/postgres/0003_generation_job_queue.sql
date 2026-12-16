-- Durable queue extensions and immutable per-job lifecycle events.
BEGIN;

-- Correct the append-only trigger body in the prior audit migration if it was
-- installed with an invalid delimiter in an early development revision.
CREATE OR REPLACE FUNCTION core_reject_audit_event_mutation()
RETURNS trigger
LANGUAGE plpgsql
AS $$
BEGIN
    RAISE EXCEPTION 'core_audit_events is append-only';
END;
$$;

ALTER TABLE core_generation_jobs
    ADD COLUMN IF NOT EXISTS operation TEXT NOT NULL DEFAULT 'generate'
        CHECK (operation IN ('generate', 'edit', 'video')),
    ADD COLUMN IF NOT EXISTS request_hash CHAR(64) NOT NULL DEFAULT repeat('0', 64),
    ADD COLUMN IF NOT EXISTS idempotency_key TEXT NOT NULL DEFAULT '',
    ADD COLUMN IF NOT EXISTS attempt_count INTEGER NOT NULL DEFAULT 0 CHECK (attempt_count >= 0),
    ADD COLUMN IF NOT EXISTS max_attempts INTEGER NOT NULL DEFAULT 3 CHECK (max_attempts BETWEEN 1 AND 10),
    ADD COLUMN IF NOT EXISTS available_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    ADD COLUMN IF NOT EXISTS lease_owner TEXT,
    ADD COLUMN IF NOT EXISTS lease_token UUID,
    ADD COLUMN IF NOT EXISTS lease_expires_at TIMESTAMPTZ,
    ADD COLUMN IF NOT EXISTS cancel_requested BOOLEAN NOT NULL DEFAULT FALSE,
    ADD COLUMN IF NOT EXISTS error_code TEXT,
    ADD COLUMN IF NOT EXISTS result_ref TEXT,
    ADD COLUMN IF NOT EXISTS finished_at TIMESTAMPTZ;

CREATE UNIQUE INDEX IF NOT EXISTS core_generation_jobs_idempotency_idx
    ON core_generation_jobs (tenant_id, owner_subject, idempotency_key)
    WHERE idempotency_key <> '';

CREATE INDEX IF NOT EXISTS core_generation_jobs_claim_idx
    ON core_generation_jobs (tenant_id, available_at, created_at)
    WHERE status = 'queued';

CREATE INDEX IF NOT EXISTS core_generation_jobs_expired_lease_idx
    ON core_generation_jobs (tenant_id, lease_expires_at)
    WHERE status = 'running';

CREATE TABLE IF NOT EXISTS core_generation_job_events (
    event_id UUID PRIMARY KEY,
    job_id UUID NOT NULL,
    tenant_id TEXT NOT NULL,
    sequence BIGINT NOT NULL CHECK (sequence > 0),
    actor_subject TEXT NOT NULL,
    event_type TEXT NOT NULL,
    from_status TEXT,
    to_status TEXT NOT NULL CHECK (to_status IN ('queued', 'running', 'succeeded', 'failed', 'cancelled')),
    reason_code TEXT,
    created_at TIMESTAMPTZ NOT NULL,
    CONSTRAINT core_generation_job_events_sequence_unique UNIQUE (tenant_id, job_id, sequence),
    CONSTRAINT core_generation_job_events_job_fk
        FOREIGN KEY (job_id) REFERENCES core_generation_jobs(job_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS core_generation_job_events_tenant_job_idx
    ON core_generation_job_events (tenant_id, job_id, sequence);

ALTER TABLE core_generation_job_events ENABLE ROW LEVEL SECURITY;
ALTER TABLE core_generation_job_events FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS core_generation_job_events_tenant ON core_generation_job_events;
CREATE POLICY core_generation_job_events_tenant ON core_generation_job_events
    FOR ALL
    USING (tenant_id = current_setting('app.tenant_id', true))
    WITH CHECK (
        tenant_id = current_setting('app.tenant_id', true)
        AND actor_subject = current_setting('app.tenant_id', true)
    );

CREATE OR REPLACE FUNCTION core_reject_job_event_mutation()
RETURNS trigger
LANGUAGE plpgsql
AS $$
BEGIN
    RAISE EXCEPTION 'core_generation_job_events is append-only';
END;
$$;

DROP TRIGGER IF EXISTS core_generation_job_events_immutable ON core_generation_job_events;
CREATE TRIGGER core_generation_job_events_immutable
    BEFORE UPDATE OR DELETE ON core_generation_job_events
    FOR EACH ROW EXECUTE FUNCTION core_reject_job_event_mutation();

COMMIT;
