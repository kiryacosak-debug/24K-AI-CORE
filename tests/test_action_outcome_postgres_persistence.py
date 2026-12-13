from pathlib import Path


MIGRATION = Path(__file__).parents[1] / "migrations/postgres/0018_action_outcome_feedback.sql"
STORE = Path(__file__).parents[1] / "src/core24k/data/persistent_experiences.py"


def test_postgres_migration_adds_immutable_observed_outcome():
    sql = MIGRATION.read_text()
    assert "ADD COLUMN IF NOT EXISTS action_outcome_value_target DOUBLE PRECISION" in sql
    assert "action_outcome_value_target IS NOT NULL" not in sql
    assert "NEW.action_outcome_value_target IS NOT DISTINCT FROM OLD.action_outcome_value_target" in sql


def test_postgres_store_round_trips_observed_outcome_in_every_lifecycle_path():
    source = STORE.read_text()
    assert "observed_action_outcome_value=(None if row[5] is None else float(row[5]))" in source
    assert "example.observed_action_outcome_value, example.source" in source
    assert source.count("action_outcome_value_target, source, license_id") >= 3


def test_postgres_migration_persists_immutable_counterfactual_action_values():
    migration = Path(__file__).parents[1] / "migrations/postgres/0019_counterfactual_action_values.sql"
    sql = migration.read_text()
    assert "ADD COLUMN IF NOT EXISTS counterfactual_action_values JSONB" in sql
    assert "NEW.counterfactual_action_values IS NOT DISTINCT FROM OLD.counterfactual_action_values" in sql

def test_postgres_migration_persists_immutable_counterfactual_action_values():
    migration = Path(__file__).parents[1] / "migrations/postgres/0019_counterfactual_action_values.sql"
    sql = migration.read_text()
    assert "ADD COLUMN IF NOT EXISTS counterfactual_action_values JSONB" in sql
    assert "NEW.counterfactual_action_values IS NOT DISTINCT FROM OLD.counterfactual_action_values" in sql
