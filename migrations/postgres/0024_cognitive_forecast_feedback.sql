BEGIN;
CREATE TABLE IF NOT EXISTS core_action_forecast_state (
 tenant_id TEXT PRIMARY KEY,state_json JSONB NOT NULL CHECK(jsonb_typeof(state_json)='object'),
 revision BIGINT NOT NULL DEFAULT 1 CHECK(revision>0),updated_at TIMESTAMPTZ NOT NULL DEFAULT now());
ALTER TABLE core_action_forecast_state ENABLE ROW LEVEL SECURITY;
ALTER TABLE core_action_forecast_state FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS core_action_forecast_state_tenant_policy ON core_action_forecast_state;
CREATE POLICY core_action_forecast_state_tenant_policy ON core_action_forecast_state
 USING(tenant_id=current_setting('app.tenant_id',true)) WITH CHECK(tenant_id=current_setting('app.tenant_id',true));
CREATE TABLE IF NOT EXISTS core_feedback_predictions (
 tenant_id TEXT NOT NULL,prediction_id TEXT NOT NULL,strategy_id TEXT NOT NULL,
 expected_outcome TEXT NOT NULL,created_at TIMESTAMPTZ NOT NULL,context_ref TEXT,
 PRIMARY KEY(tenant_id,prediction_id));
CREATE INDEX IF NOT EXISTS idx_core_feedback_strategy ON core_feedback_predictions(tenant_id,strategy_id,context_ref,created_at);
CREATE TABLE IF NOT EXISTS core_feedback_outcomes (
 tenant_id TEXT NOT NULL,outcome_id TEXT NOT NULL,prediction_id TEXT NOT NULL,
 observed_outcome TEXT NOT NULL,observed_at TIMESTAMPTZ NOT NULL,source TEXT NOT NULL,
 verified BOOLEAN NOT NULL DEFAULT FALSE,provenance TEXT,
 observed_value DOUBLE PRECISION CHECK(observed_value IS NULL OR(observed_value>=-1 AND observed_value<=1)),
 PRIMARY KEY(tenant_id,outcome_id),UNIQUE(tenant_id,prediction_id),
 FOREIGN KEY(tenant_id,prediction_id) REFERENCES core_feedback_predictions(tenant_id,prediction_id),
 CHECK(NOT verified OR(provenance IS NOT NULL AND length(btrim(provenance))>0)));
CREATE INDEX IF NOT EXISTS idx_core_feedback_outcome_time ON core_feedback_outcomes(tenant_id,observed_at,outcome_id);
ALTER TABLE core_feedback_predictions ENABLE ROW LEVEL SECURITY;
ALTER TABLE core_feedback_predictions FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS core_feedback_predictions_tenant_policy ON core_feedback_predictions;
CREATE POLICY core_feedback_predictions_tenant_policy ON core_feedback_predictions
 USING(tenant_id=current_setting('app.tenant_id',true)) WITH CHECK(tenant_id=current_setting('app.tenant_id',true));
ALTER TABLE core_feedback_outcomes ENABLE ROW LEVEL SECURITY;
ALTER TABLE core_feedback_outcomes FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS core_feedback_outcomes_tenant_policy ON core_feedback_outcomes;
CREATE POLICY core_feedback_outcomes_tenant_policy ON core_feedback_outcomes
 USING(tenant_id=current_setting('app.tenant_id',true)) WITH CHECK(tenant_id=current_setting('app.tenant_id',true));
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
CREATE INDEX IF NOT EXISTS idx_core_cognitive_observation_pending
 ON core_cognitive_observation_journal(tenant_id,recorded_at,observation_id);
ALTER TABLE core_cognitive_observation_journal ENABLE ROW LEVEL SECURITY;
ALTER TABLE core_cognitive_observation_journal FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS core_cognitive_observation_tenant_policy ON core_cognitive_observation_journal;
CREATE POLICY core_cognitive_observation_tenant_policy ON core_cognitive_observation_journal
 USING(tenant_id=current_setting('app.tenant_id',true))
 WITH CHECK(tenant_id=current_setting('app.tenant_id',true));
COMMIT;