-- Tenant-scoped bounded conversation working memory.
BEGIN;
CREATE TABLE IF NOT EXISTS core_conversation_turns (
    turn_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    conversation_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL
);
CREATE INDEX IF NOT EXISTS core_conversation_turns_scope_idx
    ON core_conversation_turns (tenant_id, conversation_id, created_at DESC, turn_id DESC);
ALTER TABLE core_conversation_turns ENABLE ROW LEVEL SECURITY;
ALTER TABLE core_conversation_turns FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS core_conversation_turns_tenant ON core_conversation_turns;
CREATE POLICY core_conversation_turns_tenant ON core_conversation_turns
    FOR ALL
    USING (tenant_id = current_setting('app.tenant_id', true))
    WITH CHECK (tenant_id = current_setting('app.tenant_id', true));
COMMIT;
