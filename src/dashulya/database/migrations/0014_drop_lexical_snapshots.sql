-- Only the retired cache used this naming convention in the derived schema.
DO $$
DECLARE
    snapshot RECORD;
BEGIN
    FOR snapshot IN
        SELECT t.schemaname, t.tablename
        FROM pg_catalog.pg_tables t
        JOIN lexical_cache_config c ON c.namespace = t.schemaname
        WHERE t.tablename ~ '^snapshot_[0-9a-f]{48}$'
    LOOP
        EXECUTE format('DROP TABLE %I.%I', snapshot.schemaname, snapshot.tablename);
    END LOOP;
END $$;

DROP TABLE lexical_snapshots;
