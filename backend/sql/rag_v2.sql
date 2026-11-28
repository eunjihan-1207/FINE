-- Run only after reviewing the import dry-run and approving the remote changes.
-- The existing filings table and all existing rows are preserved.
CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public;

DO $migration$
DECLARE
    vector_schema text;
    chunk_table text;
    embedding_type text;
BEGIN
    SELECT n.nspname INTO STRICT vector_schema
    FROM pg_extension e JOIN pg_namespace n ON n.oid = e.extnamespace
    WHERE e.extname = 'vector';

    EXECUTE format(
        'CREATE TABLE IF NOT EXISTS public.text_chunks (
            chunk_id text PRIMARY KEY,
            doc_id text NOT NULL REFERENCES public.filings(doc_id),
            document_key text NOT NULL,
            section_id text,
            section_title text,
            chunk_index integer,
            content text NOT NULL,
            source_url text,
            embedding %I.vector(1024),
            embedding_model text,
            chunk_version text NOT NULL,
            is_boilerplate boolean,
            boilerplate_reason text
        )', vector_schema);

    EXECUTE format(
        'CREATE TABLE IF NOT EXISTS public.table_chunks (
            chunk_id text PRIMARY KEY,
            doc_id text NOT NULL REFERENCES public.filings(doc_id),
            document_key text NOT NULL,
            section_id text,
            table_id text,
            part_index integer,
            table_title text,
            units text,
            periods jsonb,
            column_headers jsonb,
            row_data jsonb,
            content text NOT NULL,
            source_url text,
            embedding %I.vector(1024),
            embedding_model text,
            chunk_version text NOT NULL,
            is_boilerplate boolean,
            boilerplate_reason text
        )', vector_schema);

    FOREACH chunk_table IN ARRAY ARRAY['text_chunks', 'table_chunks'] LOOP
        EXECUTE format('ALTER TABLE public.%I ADD COLUMN IF NOT EXISTS is_boilerplate boolean', chunk_table);
        EXECUTE format('ALTER TABLE public.%I ADD COLUMN IF NOT EXISTS boilerplate_reason text', chunk_table);

        SELECT format_type(a.atttypid, a.atttypmod) INTO embedding_type
        FROM pg_attribute a
        WHERE a.attrelid = format('public.%I', chunk_table)::regclass
          AND a.attname = 'embedding' AND NOT a.attisdropped;

        IF embedding_type IS DISTINCT FROM 'vector(1024)'
           AND embedding_type IS DISTINCT FROM format('%I.vector(1024)', vector_schema) THEN
            EXECUTE format('ALTER TABLE public.%I ADD COLUMN IF NOT EXISTS embedding_v2 %I.vector(1024)',
                           chunk_table, vector_schema);
        END IF;
    END LOOP;
END
$migration$;
