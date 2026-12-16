CREATE TABLE IF NOT EXISTS core_learning_intervention_memory (
    event_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    cycle_id TEXT NOT NULL,
    benchmark_sha256 CHAR(64) NOT NULL CHECK (benchmark_sha256 ~ '^[0-9a-f]{64}$'),
    intervention_sha256 CHAR(64) NOT NULL CHECK (intervention_sha256 ~ '^[0-9a-f]{64}$'),
    intervention_parameters JSONB NOT NULL,
    baseline_sha256 CHAR(64) NOT NULL CHECK (baseline_sha256 ~ '^[0-9a-f]{64}$'),
    candidate_sha256 CHAR(64) NOT NULL CHECK (candidate_sha256 ~ '^[0-9a-f]{64}$'),
    outcome TEXT NOT NULL CHECK (outcome IN ('improved', 'regression', 'stable', 'incomparable', 'uncompared')),
    action_accuracy_delta DOUBLE PRECISION,
    value_mae_delta DOUBLE PRECISION,
    value_rmse_delta DOUBLE PRECISION,
    action_deltas JSONB NOT NULL DEFAULT '{}'::jsonb,
    new_examples INTEGER NOT NULL CHECK (new_examples >= 0),
    replay_examples INTEGER NOT NULL CHECK (replay_examples >= 0),
    created_by TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS core_learning_intervention_lookup
ON core_learning_intervention_memory
(tenant_id, model_id, benchmark_sha256, intervention_sha256, created_at);

ALTER TABLE core_learning_intervention_memory ENABLE ROW LEVEL SECURITY;
ALTER TABLE core_learning_intervention_memory FORCE ROW LEVEL SECURITY;

CREATE POLICY core_learning_intervention_tenant_policy
ON core_learning_intervention_memory
USING (tenant_id = current_setting('app.tenant_id', true))
WITH CHECK (tenant_id = current_setting('app.tenant_id', true));
