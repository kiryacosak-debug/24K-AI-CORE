-- Correct the generation-event policy: tenant isolation is enforced by
-- tenant_id, while actor_subject records who performed the action and may be
-- a user, worker, scheduler or trusted system component.
BEGIN;
DROP POLICY IF EXISTS core_generation_job_events_tenant ON core_generation_job_events;
CREATE POLICY core_generation_job_events_tenant ON core_generation_job_events
    FOR ALL
    USING (tenant_id = current_setting('app.tenant_id', true))
    WITH CHECK (tenant_id = current_setting('app.tenant_id', true));
COMMIT;
