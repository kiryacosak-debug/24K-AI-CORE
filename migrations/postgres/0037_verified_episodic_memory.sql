-- Immutable tenant/context-scoped verified episodic memory.
BEGIN;
CREATE TABLE IF NOT EXISTS core_verified_episodes (
    tenant_id TEXT NOT NULL,
    context_ref TEXT NOT NULL,
    event_id TEXT NOT NULL,
    payload_json JSONB NOT NULL,
    payload_sha256 CHAR(64) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, context_ref, event_id)
);
CREATE INDEX IF NOT EXISTS core_verified_episodes_scope_time
    ON core_verified_episodes (tenant_id, context_ref, created_at, event_id);
ALTER TABLE core_verified_episodes ENABLE ROW LEVEL SECURITY;
ALTER TABLE core_verified_episodes FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS core_verified_episodes_tenant ON core_verified_episodes;
CREATE POLICY core_verified_episodes_tenant ON core_verified_episodes
    USING (tenant_id = current_setting('app.tenant_id', true))
    WITH CHECK (tenant_id = current_setting('app.tenant_id', true));
CREATE OR REPLACE FUNCTION core_reject_verified_episode_mutation()
RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'core_verified_episodes is append-only';
END;
$$;
DROP TRIGGER IF EXISTS core_verified_episodes_immutable ON core_verified_episodes;
CREATE TRIGGER core_verified_episodes_immutable
    BEFORE UPDATE OR DELETE ON core_verified_episodes
    FOR EACH ROW EXECUTE FUNCTION core_reject_verified_episode_mutation();
COMMIT;
