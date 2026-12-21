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

-- Existing application tables: RLS policies and immutable-ledger triggers remain
-- the row-level security boundary. Do not grant the migration ledger to runtime.
DO $$
DECLARE item RECORD;
BEGIN
    FOR item IN
        SELECT schemaname, tablename
          FROM pg_tables
         WHERE schemaname = 'public'
           AND tablename <> 'core_schema_migrations'
    LOOP
        EXECUTE format(
            'GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE %I.%I TO core_runtime',
            item.schemaname, item.tablename
        );
    END LOOP;
END
$$;

GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO core_runtime;
ALTER DEFAULT PRIVILEGES FOR ROLE core_migrator IN SCHEMA public
    GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO core_runtime;
ALTER DEFAULT PRIVILEGES FOR ROLE core_migrator IN SCHEMA public
    GRANT USAGE, SELECT ON SEQUENCES TO core_runtime;

REVOKE ALL ON TABLE public.core_schema_migrations FROM core_runtime;

-- Cross-tenant relay is intentionally isolated to this one outbox table.
GRANT SELECT, UPDATE ON TABLE public.generation_resource_outbox TO core_outbox_relay;

-- The resource scheduler owns a separate schema and creates its own tables there.
CREATE SCHEMA IF NOT EXISTS core_scheduler AUTHORIZATION core_scheduler;
ALTER SCHEMA core_scheduler OWNER TO core_scheduler;
GRANT USAGE, CREATE ON SCHEMA core_scheduler TO core_scheduler;
