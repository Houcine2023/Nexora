CREATE TABLE IF NOT EXISTS chat_sessions (
    session_id          TEXT PRIMARY KEY,
    vendor              TEXT NOT NULL DEFAULT '',
    model               TEXT NOT NULL DEFAULT '',
    summary_model       TEXT NOT NULL DEFAULT '',
    estimated_tokens    INTEGER NOT NULL DEFAULT 0,
    total_turns         INTEGER NOT NULL DEFAULT 0,
    compacted_turns     INTEGER NOT NULL DEFAULT 0,
    compaction_count    INTEGER NOT NULL DEFAULT 0,
    has_summary         BOOLEAN NOT NULL DEFAULT FALSE,
    summary_chars       INTEGER NOT NULL DEFAULT 0,
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS chat_messages (
    id                  BIGSERIAL PRIMARY KEY,
    session_id          TEXT NOT NULL REFERENCES chat_sessions(session_id) ON DELETE CASCADE,
    seq                 INTEGER NOT NULL,
    role                TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
    content             TEXT NOT NULL,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (session_id, seq)
);

CREATE INDEX IF NOT EXISTS idx_chat_messages_session_seq
    ON chat_messages (session_id, seq);

CREATE TABLE IF NOT EXISTS chat_compactions (
    session_id          TEXT PRIMARY KEY REFERENCES chat_sessions(session_id) ON DELETE CASCADE,
    summary             TEXT NOT NULL DEFAULT '',
    compacted_turns     INTEGER NOT NULL DEFAULT 0,
    compaction_count    INTEGER NOT NULL DEFAULT 0,
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS user_memories (
    id                  TEXT PRIMARY KEY,
    namespace           TEXT NOT NULL DEFAULT 'global',
    content             TEXT NOT NULL,
    content_hash        TEXT NOT NULL,
    category            TEXT NOT NULL DEFAULT 'fact',
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (namespace, content_hash)
);

CREATE INDEX IF NOT EXISTS idx_user_memories_namespace_updated
    ON user_memories (namespace, updated_at DESC);