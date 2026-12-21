-- Run with a PostgreSQL administrator after creating the target database.
-- This script creates role identities and least-privilege boundaries only.
-- Set login passwords separately through your secret manager / psql \password.
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'core_migrator') THEN
        CREATE ROLE core_migrator LOGIN NOSUPERUSER NOBYPASSRLS;
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'core_runtime') THEN
        CREATE ROLE core_runtime LOGIN NOSUPERUSER NOBYPASSRLS;
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'core_outbox_relay') THEN
        CREATE ROLE core_outbox_relay LOGIN NOSUPERUSER BYPASSRLS;
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'core_scheduler') THEN
        CREATE ROLE core_scheduler LOGIN NOSUPERUSER NOBYPASSRLS;
    END IF;
END
$$;

ALTER ROLE core_migrator NOSUPERUSER NOBYPASSRLS;
ALTER ROLE core_runtime NOSUPERUSER NOBYPASSRLS;
ALTER ROLE core_outbox_relay NOSUPERUSER BYPASSRLS;
ALTER ROLE core_scheduler NOSUPERUSER NOBYPASSRLS;

GRANT USAGE ON SCHEMA public TO core_runtime, core_migrator, core_outbox_relay;
GRANT CREATE ON SCHEMA public TO core_migrator;

-- Grant runtime DML only on tables with both enabled and forced RLS.
-- Tables without a verified tenant-RLS boundary are deliberately excluded.
DO $$
DECLARE item RECORD;
BEGIN
    FOR item IN
        SELECT namespace.nspname AS schemaname, relation.relname AS tablename
          FROM pg_class AS relation
          JOIN pg_namespace AS namespace ON namespace.oid = relation.relnamespace
         WHERE namespace.nspname = 'public'
           AND relation.relkind = 'r'
           AND relation.relname <> 'core_schema_migrations'
           AND relation.relrowsecurity
           AND relation.relforcerowsecurity
    LOOP
        EXECUTE format(
            'GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE %I.%I TO core_runtime',
            item.schemaname, item.tablename
        );
    END LOOP;
END
$$;

GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO core_runtime;
-- Re-run this role bootstrap after adding migrations so new RLS tables are
-- granted only after both RLS flags and policies have been installed.
DO $
BEGIN
    IF to_regclass('public.core_schema_migrations') IS NOT NULL THEN
        EXECUTE 'REVOKE ALL ON TABLE public.core_schema_migrations FROM core_runtime';
    END IF;
    -- Cross-tenant relay is intentionally isolated to this one outbox table.
    IF to_regclass('public.generation_resource_outbox') IS NOT NULL THEN
        EXECUTE 'GRANT SELECT, UPDATE ON TABLE public.generation_resource_outbox TO core_outbox_relay';
    END IF;
END
$;

-- The resource scheduler owns a separate schema and creates its own tables there.
CREATE SCHEMA IF NOT EXISTS core_scheduler AUTHORIZATION core_scheduler;
ALTER SCHEMA core_scheduler OWNER TO core_scheduler;
GRANT USAGE, CREATE ON SCHEMA core_scheduler TO core_scheduler;
