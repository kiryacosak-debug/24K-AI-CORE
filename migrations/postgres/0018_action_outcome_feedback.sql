-- Preserve explicitly observed action outcomes in the shared durable corpus.
BEGIN;

ALTER TABLE core_cognitive_experiences
    ADD COLUMN IF NOT EXISTS action_outcome_value_target DOUBLE PRECISION
    CHECK (action_outcome_value_target IS NULL OR
           (action_outcome_value_target >= -1 AND action_outcome_value_target <= 1));

CREATE OR REPLACE FUNCTION core_reject_cognitive_experience_mutation()
RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'UPDATE'
       AND NEW.tenant_id = OLD.tenant_id
       AND NEW.example_id = OLD.example_id
       AND NEW.group_id = OLD.group_id
       AND NEW.text = OLD.text
       AND NEW.text_sha256 = OLD.text_sha256
       AND NEW.action_id = OLD.action_id
       AND NEW.value_target = OLD.value_target
       AND NEW.action_outcome_value_target IS NOT DISTINCT FROM OLD.action_outcome_value_target
       AND NEW.source = OLD.source
       AND NEW.license_id = OLD.license_id
       AND NEW.rights_verified = OLD.rights_verified
       AND NEW.created_at = OLD.created_at
       AND ((OLD.ingestion_state = 'pending_memory' AND NEW.ingestion_state = 'memory_committed')
         OR (OLD.ingestion_state = 'memory_committed' AND NEW.ingestion_state = 'ready_for_training'))
    THEN
        RETURN NEW;
    END IF;
    RAISE EXCEPTION 'cognitive experience payload is immutable; only forward lifecycle transitions are allowed';
END;
$$;

COMMIT;
