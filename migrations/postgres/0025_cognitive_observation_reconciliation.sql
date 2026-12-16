BEGIN;
-- Upgrade-safe: 0024 may already be deployed without the observation journal.
CREATE TABLE IF NOT EXISTS core_cognitive_observation_journal (
 tenant_id TEXT NOT NULL,
 observation_id TEXT NOT NULL,
 prediction_id TEXT NOT NULL,
 payload_sha256 CHAR(64) NOT NULL,
 payload_json JSONB NOT NULL CHECK(jsonb_typeof(payload_json)='object'),
 recorded_at TIMESTAMPTZ NOT NULL DEFAULT now(),
 PRIMARY KEY(tenant_id,observation_id),
 FOREIGN KEY(tenant_id,prediction_id) REFERENCES core_feedback_predictions(tenant_id,prediction_id)
);
ALTER TABLE core_cognitive_observation_journal
 ADD COLUMN IF NOT EXISTS status TEXT NOT NULL DEFAULT 'pending'
 CHECK(status IN ('pending','processing','retry','processed','dead'));
ALTER TABLE core_cognitive_observation_journal
 ADD COLUMN IF NOT EXISTS attempts INTEGER NOT NULL DEFAULT 0 CHECK(attempts>=0);
ALTER TABLE core_cognitive_observation_journal
 ADD COLUMN IF NOT EXISTS available_at TIMESTAMPTZ NOT NULL DEFAULT now();
ALTER TABLE core_cognitive_observation_journal ADD COLUMN IF NOT EXISTS lease_owner TEXT;
ALTER TABLE core_cognitive_observation_journal ADD COLUMN IF NOT EXISTS lease_token TEXT;
ALTER TABLE core_cognitive_observation_journal ADD COLUMN IF NOT EXISTS lease_expires_at TIMESTAMPTZ;
ALTER TABLE core_cognitive_observation_journal ADD COLUMN IF NOT EXISTS processed_at TIMESTAMPTZ;
ALTER TABLE core_cognitive_observation_journal ADD COLUMN IF NOT EXISTS last_error_code TEXT;
ALTER TABLE core_cognitive_observation_journal ADD COLUMN IF NOT EXISTS reconciliation_json JSONB;
CREATE INDEX IF NOT EXISTS idx_core_cognitive_observation_claim
 ON core_cognitive_observation_journal(tenant_id,status,available_at,recorded_at,observation_id);
ALTER TABLE core_cognitive_observation_journal ENABLE ROW LEVEL SECURITY;
ALTER TABLE core_cognitive_observation_journal FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS core_cognitive_observation_tenant_policy ON core_cognitive_observation_journal;
CREATE POLICY core_cognitive_observation_tenant_policy ON core_cognitive_observation_journal
 USING(tenant_id=current_setting('app.tenant_id',true))
 WITH CHECK(tenant_id=current_setting('app.tenant_id',true));
COMMIT;
