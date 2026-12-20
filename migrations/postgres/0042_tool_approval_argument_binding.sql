-- Bind every outstanding approval to the exact canonical argument payload.
BEGIN;

ALTER TABLE core_tool_approval_tokens
    ADD COLUMN IF NOT EXISTS arguments_sha256 CHAR(64);

-- Tokens issued by the previous schema did not bind arguments. Revoke them
-- rather than silently granting them the stronger semantics of this migration.
UPDATE core_tool_approval_tokens
   SET consumed_at = COALESCE(consumed_at, now()),
       arguments_sha256 = repeat('0', 64)
 WHERE arguments_sha256 IS NULL;

ALTER TABLE core_tool_approval_tokens
    ALTER COLUMN arguments_sha256 SET NOT NULL;

ALTER TABLE core_tool_approval_tokens
    DROP CONSTRAINT IF EXISTS core_tool_approval_arguments_sha256_check;

ALTER TABLE core_tool_approval_tokens
    ADD CONSTRAINT core_tool_approval_arguments_sha256_check
    CHECK (arguments_sha256 ~ '^[0-9a-f]{64}$');

COMMIT;
