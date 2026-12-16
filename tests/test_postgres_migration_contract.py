from pathlib import Path


MIGRATION = Path(__file__).parents[1] / "migrations/postgres/0001_tenant_storage.sql"


def test_all_tenant_tables_enable_and_force_rls():
    sql = MIGRATION.read_text()
    for table in (
        "core_profiles",
        "core_profile_assets",
        "core_generation_jobs",
        "core_system_templates",
    ):
        assert f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY" in sql
        assert f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY" in sql


def test_private_profile_select_is_tenant_scoped_with_explicit_public_exception():
    sql = MIGRATION.read_text()
    assert "tenant_id = current_setting('app.tenant_id', true)" in sql
    assert "OR visibility = 'public'" in sql


def test_profile_insert_and_update_cannot_forge_owner_or_tenant():
    sql = MIGRATION.read_text()
    assert "owner_subject = current_setting('app.tenant_id', true)" in sql
    assert "WITH CHECK" in sql
    assert "CONSTRAINT core_profiles_owner_tenant_match CHECK (owner_subject = tenant_id)" in sql


def test_reference_assets_are_private_and_tenant_scoped():
    sql = MIGRATION.read_text()
    assert "CREATE POLICY core_profile_assets_tenant" in sql
    assert "USING (tenant_id = current_setting('app.tenant_id', true))" in sql


def test_system_templates_have_separate_table_and_read_policy():
    sql = MIGRATION.read_text()
    assert "CREATE TABLE IF NOT EXISTS core_system_templates" in sql
    assert "CREATE POLICY core_system_templates_read" in sql
    assert "USING (enabled = TRUE)" in sql


def test_migration_forbids_system_template_rows_in_user_profile_table():
    sql = MIGRATION.read_text()
    assert "is_system_template BOOLEAN NOT NULL DEFAULT FALSE CHECK (is_system_template = FALSE)" in sql
