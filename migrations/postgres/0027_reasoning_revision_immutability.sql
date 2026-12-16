BEGIN;
CREATE OR REPLACE FUNCTION core_reject_reasoning_revision_mutation()
RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
 RAISE EXCEPTION 'reasoning revision records are append-only' USING ERRCODE='55000';
END;
$$;
DROP TRIGGER IF EXISTS core_reasoning_revision_proposals_immutable ON core_reasoning_revision_proposals;
CREATE TRIGGER core_reasoning_revision_proposals_immutable
 BEFORE UPDATE OR DELETE ON core_reasoning_revision_proposals
 FOR EACH ROW EXECUTE FUNCTION core_reject_reasoning_revision_mutation();
DROP TRIGGER IF EXISTS core_reasoning_revision_decisions_immutable ON core_reasoning_revision_decisions;
CREATE TRIGGER core_reasoning_revision_decisions_immutable
 BEFORE UPDATE OR DELETE ON core_reasoning_revision_decisions
 FOR EACH ROW EXECUTE FUNCTION core_reject_reasoning_revision_mutation();
COMMIT;
