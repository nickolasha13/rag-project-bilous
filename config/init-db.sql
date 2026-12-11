-- Initialize PostgreSQL extensions for hybrid dense (pgvector) + sparse BM25 (pg_search) retrieval
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_search;
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

CREATE TABLE IF NOT EXISTS rag_chunks (
    chunk_id         TEXT PRIMARY KEY,
    doc_id           TEXT NOT NULL,
    chunk_index      INT NOT NULL,
    chunk_count      INT NOT NULL,
    title            TEXT NOT NULL,
    publication_date TEXT NOT NULL,
    word_count       INT NOT NULL,
    char_count       INT NOT NULL,
    text             TEXT NOT NULL,
    embedding        vector(384) NOT NULL
);
