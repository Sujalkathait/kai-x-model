-- Kai Model PostgreSQL schema
-- Layers covered: users, chats (+ messages), documents (+ chunks), weights.
--
-- Apply with:
--   psql "$DATABASE_URL" -f docs/schema.sql
--
-- Notes:
-- * Vanilla PostgreSQL (13+) only; no extensions needed (gen_random_uuid()
--   is core since PG13, so no pgcrypto) and no pgvector dependency. Document chunk
--   embeddings are stored as REAL[] so the schema runs anywhere, and can be
--   migrated to pgvector later without changing table names.
-- * File bytes and model weights live in object/file storage; these tables
--   store metadata, extracted text/chunks, URIs and SHA-256 checksums.
-- * Passwords are never stored in plain text. password_hash is nullable so
--   external auth providers can be used instead.

BEGIN;

CREATE OR REPLACE FUNCTION set_updated_at()
RETURNS trigger
LANGUAGE plpgsql
AS $$
BEGIN
    NEW.updated_at = now();
    RETURN NEW;
END;
$$;

-- ---------------------------------------------------------------------------
-- Users
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS users (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    email           text NOT NULL,
    display_name    text NOT NULL DEFAULT '',
    password_hash   text,
    auth_provider   text NOT NULL DEFAULT 'local',
    auth_subject    text,
    is_active       boolean NOT NULL DEFAULT true,
    created_at      timestamptz NOT NULL DEFAULT now(),
    updated_at      timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT users_email_not_blank CHECK (btrim(email) <> ''),
    CONSTRAINT users_email_lowercase CHECK (email = lower(email))
);

CREATE UNIQUE INDEX IF NOT EXISTS users_email_unique
    ON users (email);

CREATE UNIQUE INDEX IF NOT EXISTS users_auth_identity_unique
    ON users (auth_provider, auth_subject)
    WHERE auth_subject IS NOT NULL;

DROP TRIGGER IF EXISTS users_set_updated_at ON users;
CREATE TRIGGER users_set_updated_at
    BEFORE UPDATE ON users
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();

-- ---------------------------------------------------------------------------
-- Chats and messages
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS chats (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id         uuid NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    title           text NOT NULL DEFAULT 'New chat',
    system_prompt   text NOT NULL DEFAULT '',
    archived_at     timestamptz,
    created_at      timestamptz NOT NULL DEFAULT now(),
    updated_at      timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS chats_user_recent_idx
    ON chats (user_id, updated_at DESC)
    WHERE archived_at IS NULL;

DROP TRIGGER IF EXISTS chats_set_updated_at ON chats;
CREATE TRIGGER chats_set_updated_at
    BEFORE UPDATE ON chats
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();

CREATE TABLE IF NOT EXISTS chat_messages (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    chat_id         uuid NOT NULL REFERENCES chats (id) ON DELETE CASCADE,
    role            text NOT NULL,
    content         text NOT NULL,
    source_document_id uuid,
    metadata        jsonb NOT NULL DEFAULT '{}'::jsonb,
    created_at      timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT chat_messages_role_check
        CHECK (role IN ('system', 'user', 'assistant')),
    CONSTRAINT chat_messages_content_not_blank CHECK (btrim(content) <> '')
);

CREATE INDEX IF NOT EXISTS chat_messages_chat_time_idx
    ON chat_messages (chat_id, created_at, id);

-- ---------------------------------------------------------------------------
-- Documents and retrieval chunks
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS documents (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id         uuid NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    chat_id         uuid REFERENCES chats (id) ON DELETE SET NULL,
    filename        text NOT NULL,
    mime_type       text NOT NULL DEFAULT 'application/octet-stream',
    size_bytes      bigint NOT NULL DEFAULT 0,
    sha256          text NOT NULL,
    storage_uri     text NOT NULL,
    extracted_chars integer NOT NULL DEFAULT 0,
    chunk_count     integer NOT NULL DEFAULT 0,
    status          text NOT NULL DEFAULT 'uploaded',
    error_message   text,
    metadata        jsonb NOT NULL DEFAULT '{}'::jsonb,
    created_at      timestamptz NOT NULL DEFAULT now(),
    updated_at      timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT documents_filename_not_blank CHECK (btrim(filename) <> ''),
    CONSTRAINT documents_size_non_negative CHECK (size_bytes >= 0),
    CONSTRAINT documents_counts_non_negative
        CHECK (extracted_chars >= 0 AND chunk_count >= 0),
    CONSTRAINT documents_sha256_hex
        CHECK (sha256 ~ '^[0-9a-f]{64}$'),
    CONSTRAINT documents_status_check
        CHECK (status IN ('uploaded', 'extracting', 'ready', 'failed', 'needs_ocr'))
);

-- Same user uploading the same bytes twice reuses one document row.
CREATE UNIQUE INDEX IF NOT EXISTS documents_user_sha256_unique
    ON documents (user_id, sha256);

CREATE INDEX IF NOT EXISTS documents_user_recent_idx
    ON documents (user_id, created_at DESC);

CREATE INDEX IF NOT EXISTS documents_chat_idx
    ON documents (chat_id)
    WHERE chat_id IS NOT NULL;

DROP TRIGGER IF EXISTS documents_set_updated_at ON documents;
CREATE TRIGGER documents_set_updated_at
    BEFORE UPDATE ON documents
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();

-- Link an assistant answer back to the document it was retrieved from.
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conname = 'chat_messages_source_document_fk'
    ) THEN
        ALTER TABLE chat_messages
            ADD CONSTRAINT chat_messages_source_document_fk
            FOREIGN KEY (source_document_id)
            REFERENCES documents (id)
            ON DELETE SET NULL;
    END IF;
END;
$$;

CREATE TABLE IF NOT EXISTS document_chunks (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id     uuid NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    chunk_index     integer NOT NULL,
    content         text NOT NULL,
    char_start      integer,
    char_end        integer,
    token_count     integer,
    embedding       real[],
    content_tsv     tsvector GENERATED ALWAYS AS
                        (to_tsvector('simple', content)) STORED,
    metadata        jsonb NOT NULL DEFAULT '{}'::jsonb,
    created_at      timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT document_chunks_index_non_negative CHECK (chunk_index >= 0),
    CONSTRAINT document_chunks_content_not_blank CHECK (btrim(content) <> ''),
    CONSTRAINT document_chunks_offsets_check CHECK (
        (char_start IS NULL OR char_start >= 0)
        AND (char_end IS NULL OR char_start IS NULL OR char_end >= char_start)
    ),
    CONSTRAINT document_chunks_token_count_check
        CHECK (token_count IS NULL OR token_count >= 0),
    CONSTRAINT document_chunks_document_index_unique
        UNIQUE (document_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS document_chunks_document_idx
    ON document_chunks (document_id, chunk_index);

CREATE INDEX IF NOT EXISTS document_chunks_content_tsv_idx
    ON document_chunks USING gin (content_tsv);

-- ---------------------------------------------------------------------------
-- Model weights registry
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS weights (
    id                  uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    version             text NOT NULL,
    architecture        text NOT NULL DEFAULT 'kai-transformer',
    config              jsonb NOT NULL DEFAULT '{}'::jsonb,
    parameter_count     bigint NOT NULL,
    vocab_size          integer NOT NULL,
    context_length      integer NOT NULL,
    storage_uri         text NOT NULL,
    sha256              text NOT NULL,
    tokenizer_uri       text,
    tokenizer_sha256    text,
    training_data       jsonb NOT NULL DEFAULT '{}'::jsonb,
    metrics             jsonb NOT NULL DEFAULT '{}'::jsonb,
    status              text NOT NULL DEFAULT 'candidate',
    is_active           boolean NOT NULL DEFAULT false,
    created_by          uuid REFERENCES users (id) ON DELETE SET NULL,
    created_at          timestamptz NOT NULL DEFAULT now(),
    updated_at          timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT weights_version_not_blank CHECK (btrim(version) <> ''),
    CONSTRAINT weights_counts_positive CHECK (
        parameter_count > 0 AND vocab_size > 0 AND context_length > 0
    ),
    CONSTRAINT weights_sha256_hex CHECK (sha256 ~ '^[0-9a-f]{64}$'),
    CONSTRAINT weights_tokenizer_sha256_hex CHECK (
        tokenizer_sha256 IS NULL OR tokenizer_sha256 ~ '^[0-9a-f]{64}$'
    ),
    CONSTRAINT weights_status_check
        CHECK (status IN ('candidate', 'active', 'archived', 'failed'))
);

CREATE UNIQUE INDEX IF NOT EXISTS weights_version_unique
    ON weights (version);

-- At most one deployed/active weights version at a time.
CREATE UNIQUE INDEX IF NOT EXISTS weights_one_active_idx
    ON weights (is_active)
    WHERE is_active;

CREATE INDEX IF NOT EXISTS weights_created_idx
    ON weights (created_at DESC);

DROP TRIGGER IF EXISTS weights_set_updated_at ON weights;
CREATE TRIGGER weights_set_updated_at
    BEFORE UPDATE ON weights
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();

COMMENT ON TABLE users IS 'Kai Model accounts; password_hash stores a hash only, never plain text.';
COMMENT ON TABLE chats IS 'Chat sessions, including the editable system prompt used for the session.';
COMMENT ON TABLE chat_messages IS 'Messages in a chat; assistant rows may cite a source document.';
COMMENT ON TABLE documents IS 'Uploaded source files and extraction status; bytes live at storage_uri.';
COMMENT ON TABLE document_chunks IS 'Retrieval chunks with optional embedding and full-text index.';
COMMENT ON TABLE weights IS 'Trained model weights registry; exactly one row may be active.';

COMMIT;
