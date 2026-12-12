from pathlib import Path


MIGRATION = (
    Path(__file__).parents[1]
    / "migrations/postgres/0006_model_active_versions.sql"
)


def test_model_active_version_table_is_tenant_scoped_and_forces_rls():
    sql = MIGRATION.read_text()
    assert "PRIMARY KEY (tenant_id, model_id)" in sql
    assert "ALTER TABLE core_model_active_versions ENABLE ROW LEVEL SECURITY" in sql
    assert "ALTER TABLE core_model_active_versions FORCE ROW LEVEL SECURITY" in sql
    assert "tenant_id = current_setting('app.tenant_id', true)" in sql
