-- Durable, tenant-isolated, immutable canonical character identity profiles.
BEGIN;
CREATE TABLE IF NOT EXISTS core_character_identity_profiles (
    tenant_id TEXT NOT NULL,
    character_id TEXT NOT NULL,
    version BIGINT NOT NULL CHECK (version >= 1),
    profile_json JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, character_id, version)
);
CREATE INDEX IF NOT EXISTS core_character_identity_profiles_latest_idx
    ON core_character_identity_profiles (tenant_id, character_id, version DESC);
ALTER TABLE core_character_identity_profiles ENABLE ROW LEVEL SECURITY;
ALTER TABLE core_character_identity_profiles FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS core_character_identity_profiles_tenant
    ON core_character_identity_profiles;
CREATE POLICY core_character_identity_profiles_tenant
    ON core_character_identity_profiles
    FOR ALL
    USING (tenant_id = current_setting('app.tenant_id', true))
    WITH CHECK (tenant_id = current_setting('app.tenant_id', true));
CREATE OR REPLACE FUNCTION core_reject_identity_profile_mutation()
RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'canonical identity profile versions are immutable'
        USING ERRCODE = '55000';
END;
$$;
DROP TRIGGER IF EXISTS core_identity_profile_immutable
    ON core_character_identity_profiles;
CREATE TRIGGER core_identity_profile_immutable
    BEFORE UPDATE OR DELETE ON core_character_identity_profiles
    FOR EACH ROW EXECUTE FUNCTION core_reject_identity_profile_mutation();
COMMIT;
