from pathlib import Path


def test_audit_migration_enforces_tenant_isolation_and_append_only_event_policy():
    sql = Path("migrations/postgres/0002_audit_versions.sql").read_text()
    assert "ENABLE ROW LEVEL SECURITY" in sql
    assert "FORCE ROW LEVEL SECURITY" in sql
    assert "current_setting('app.tenant_id', true)" in sql
    assert "UNIQUE (tenant_id, sequence)" in sql
    assert "UNIQUE (tenant_id, resource_type, resource_id, resource_version)" in sql
    assert "FOR INSERT" in sql
    assert "FOR SELECT" in sql
    assert "FOR UPDATE" not in sql
    assert "FOR DELETE" not in sql\n    assert "BEFORE UPDATE OR DELETE ON core_audit_events" in sql\n    assert "core_audit_events is append-only" in sql
