BEGIN;
CREATE TABLE IF NOT EXISTS core_reasoning_revision_proposals (
 tenant_id TEXT NOT NULL, proposal_id TEXT NOT NULL, prediction_id TEXT NOT NULL,
 created_at TIMESTAMPTZ NOT NULL,
 proposal_json JSONB NOT NULL CHECK(jsonb_typeof(proposal_json)='object'),
 PRIMARY KEY(tenant_id,proposal_id),
 FOREIGN KEY(tenant_id,prediction_id) REFERENCES core_feedback_predictions(tenant_id,prediction_id));
CREATE INDEX IF NOT EXISTS idx_core_reasoning_revision_proposals_time ON core_reasoning_revision_proposals(tenant_id,created_at,proposal_id);
ALTER TABLE core_reasoning_revision_proposals ENABLE ROW LEVEL SECURITY;
ALTER TABLE core_reasoning_revision_proposals FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS core_reasoning_revision_proposals_tenant ON core_reasoning_revision_proposals;
CREATE POLICY core_reasoning_revision_proposals_tenant ON core_reasoning_revision_proposals FOR ALL
 USING(tenant_id=current_setting('app.tenant_id',true)) WITH CHECK(tenant_id=current_setting('app.tenant_id',true));
CREATE TABLE IF NOT EXISTS core_reasoning_revision_decisions (
 tenant_id TEXT NOT NULL, decision_id TEXT NOT NULL, proposal_id TEXT NOT NULL,
 status TEXT NOT NULL CHECK(status IN ('accepted','rejected')), decided_at TIMESTAMPTZ NOT NULL,
 decision_json JSONB NOT NULL CHECK(jsonb_typeof(decision_json)='object'),
 PRIMARY KEY(tenant_id,decision_id), UNIQUE(tenant_id,proposal_id),
 FOREIGN KEY(tenant_id,proposal_id) REFERENCES core_reasoning_revision_proposals(tenant_id,proposal_id));
CREATE INDEX IF NOT EXISTS idx_core_reasoning_revision_decisions_time ON core_reasoning_revision_decisions(tenant_id,decided_at,decision_id);
ALTER TABLE core_reasoning_revision_decisions ENABLE ROW LEVEL SECURITY;
ALTER TABLE core_reasoning_revision_decisions FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS core_reasoning_revision_decisions_tenant ON core_reasoning_revision_decisions;
CREATE POLICY core_reasoning_revision_decisions_tenant ON core_reasoning_revision_decisions FOR ALL
 USING(tenant_id=current_setting('app.tenant_id',true)) WITH CHECK(tenant_id=current_setting('app.tenant_id',true));
COMMIT;
