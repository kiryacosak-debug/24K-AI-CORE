-- Tenant-scoped durable character profiles. System templates remain trusted code-owned records.
BEGIN;
CREATE TABLE IF NOT EXISTS core_character_profiles (
    tenant_id TEXT NOT NULL,
    profile_id TEXT NOT NULL,
    owner_id TEXT NOT NULL,
    visibility TEXT NOT NULL CHECK (visibility IN ('private','public')),
    is_system_template BOOLEAN NOT NULL DEFAULT FALSE CHECK (is_system_template = FALSE),
    display_name TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, profile_id)
);
CREATE INDEX IF NOT EXISTS core_character_profiles_owner
    ON core_character_profiles (tenant_id, owner_id, profile_id);
ALTER TABLE core_character_profiles ENABLE ROW LEVEL SECURITY;
ALTER TABLE core_character_profiles FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS core_character_profiles_tenant ON core_character_profiles;
CREATE POLICY core_character_profiles_tenant ON core_character_profiles
    USING (tenant_id = current_setting('app.tenant_id', true))
    WITH CHECK (tenant_id = current_setting('app.tenant_id', true));
COMMIT;
