-- 24K AI CORE — tenant-scoped persistence baseline.
-- Apply with a privileged migration role. Runtime role must not own these tables,
-- must not have BYPASSRLS, and must never be exposed to browsers or end users.
BEGIN;

CREATE TABLE IF NOT EXISTS core_profiles (
    profile_id UUID PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    owner_subject TEXT NOT NULL,
    visibility TEXT NOT NULL DEFAULT 'private'
        CHECK (visibility IN ('private', 'public')),
    display_name TEXT NOT NULL DEFAULT '',
    profile_payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    is_system_template BOOLEAN NOT NULL DEFAULT FALSE CHECK (is_system_template = FALSE),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT core_profiles_owner_tenant_match CHECK (owner_subject = tenant_id),
    CONSTRAINT core_profiles_tenant_profile_unique UNIQUE (tenant_id, profile_id)
);

CREATE INDEX IF NOT EXISTS core_profiles_tenant_owner_idx
    ON core_profiles (tenant_id, owner_subject);
CREATE INDEX IF NOT EXISTS core_profiles_public_idx
    ON core_profiles (visibility) WHERE visibility = 'public';

CREATE TABLE IF NOT EXISTS core_profile_assets (
    asset_id UUID PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    owner_subject TEXT NOT NULL,
    profile_id UUID NOT NULL,
    object_key TEXT NOT NULL UNIQUE,
    asset_kind TEXT NOT NULL CHECK (asset_kind IN ('face_reference', 'pose_reference', 'body_reference', 'other')),
    content_sha256 CHAR(64) NOT NULL,
    media_type TEXT NOT NULL,
    byte_size BIGINT NOT NULL CHECK (byte_size > 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT core_profile_assets_owner_tenant_match CHECK (owner_subject = tenant_id),
    CONSTRAINT core_profile_assets_object_tenant_unique UNIQUE (tenant_id, object_key),
    CONSTRAINT core_profile_assets_same_tenant_profile_fk
        FOREIGN KEY (tenant_id, profile_id)
        REFERENCES core_profiles(tenant_id, profile_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS core_profile_assets_tenant_profile_idx
    ON core_profile_assets (tenant_id, profile_id);

CREATE TABLE IF NOT EXISTS core_generation_jobs (
    job_id UUID PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    owner_subject TEXT NOT NULL,
    profile_id UUID,
    status TEXT NOT NULL DEFAULT 'queued'
        CHECK (status IN ('queued', 'running', 'succeeded', 'failed', 'cancelled')),
    request_payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    result_object_key TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT core_generation_jobs_owner_tenant_match CHECK (owner_subject = tenant_id),
    CONSTRAINT core_generation_jobs_same_tenant_profile_fk
        FOREIGN KEY (tenant_id, profile_id)
        REFERENCES core_profiles(tenant_id, profile_id) ON DELETE RESTRICT
);

CREATE INDEX IF NOT EXISTS core_generation_jobs_tenant_created_idx
    ON core_generation_jobs (tenant_id, created_at DESC);

-- Trusted generic templates live separately from tenant-owned character profiles.
CREATE TABLE IF NOT EXISTS core_system_templates (
    template_id UUID PRIMARY KEY,
    slug TEXT NOT NULL UNIQUE,
    display_name TEXT NOT NULL,
    template_payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    enabled BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

ALTER TABLE core_profiles ENABLE ROW LEVEL SECURITY;
ALTER TABLE core_profiles FORCE ROW LEVEL SECURITY;
ALTER TABLE core_profile_assets ENABLE ROW LEVEL SECURITY;
ALTER TABLE core_profile_assets FORCE ROW LEVEL SECURITY;
ALTER TABLE core_generation_jobs ENABLE ROW LEVEL SECURITY;
ALTER TABLE core_generation_jobs FORCE ROW LEVEL SECURITY;
ALTER TABLE core_system_templates ENABLE ROW LEVEL SECURITY;
ALTER TABLE core_system_templates FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS core_profiles_select ON core_profiles;
CREATE POLICY core_profiles_select ON core_profiles
    FOR SELECT
    USING (
        tenant_id = current_setting('app.tenant_id', true)
        OR visibility = 'public'
    );

DROP POLICY IF EXISTS core_profiles_insert ON core_profiles;
CREATE POLICY core_profiles_insert ON core_profiles
    FOR INSERT
    WITH CHECK (
        tenant_id = current_setting('app.tenant_id', true)
        AND owner_subject = current_setting('app.tenant_id', true)
    );

DROP POLICY IF EXISTS core_profiles_update ON core_profiles;
CREATE POLICY core_profiles_update ON core_profiles
    FOR UPDATE
    USING (
        tenant_id = current_setting('app.tenant_id', true)
        AND owner_subject = current_setting('app.tenant_id', true)
    )
    WITH CHECK (
        tenant_id = current_setting('app.tenant_id', true)
        AND owner_subject = current_setting('app.tenant_id', true)
    );

DROP POLICY IF EXISTS core_profiles_delete ON core_profiles;
CREATE POLICY core_profiles_delete ON core_profiles
    FOR DELETE
    USING (
        tenant_id = current_setting('app.tenant_id', true)
        AND owner_subject = current_setting('app.tenant_id', true)
    );

-- Reference images are private even when the profile metadata is public.
DROP POLICY IF EXISTS core_profile_assets_tenant ON core_profile_assets;
CREATE POLICY core_profile_assets_tenant ON core_profile_assets
    FOR ALL
    USING (tenant_id = current_setting('app.tenant_id', true))
    WITH CHECK (tenant_id = current_setting('app.tenant_id', true));

DROP POLICY IF EXISTS core_generation_jobs_tenant ON core_generation_jobs;
CREATE POLICY core_generation_jobs_tenant ON core_generation_jobs
    FOR ALL
    USING (
        tenant_id = current_setting('app.tenant_id', true)
        AND owner_subject = current_setting('app.tenant_id', true)
    )
    WITH CHECK (
        tenant_id = current_setting('app.tenant_id', true)
        AND owner_subject = current_setting('app.tenant_id', true)
    );

DROP POLICY IF EXISTS core_system_templates_read ON core_system_templates;
CREATE POLICY core_system_templates_read ON core_system_templates
    FOR SELECT
    USING (enabled = TRUE);

COMMIT;
