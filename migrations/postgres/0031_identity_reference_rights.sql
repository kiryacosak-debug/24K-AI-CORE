-- Explicit rights attestations for canonical identity reference assets.
BEGIN;
ALTER TABLE core_identity_references
    ADD COLUMN IF NOT EXISTS rights_verified BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE core_identity_references
    ADD COLUMN IF NOT EXISTS rights_provenance TEXT NOT NULL DEFAULT '';
COMMIT;
