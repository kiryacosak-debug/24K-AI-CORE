CREATE UNIQUE INDEX IF NOT EXISTS core_learning_intervention_cycle_unique
ON core_learning_intervention_memory (tenant_id, model_id, cycle_id);
