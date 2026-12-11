-- Initialize PostgreSQL extensions for hybrid dense (pgvector) + sparse BM25 (pg_search) retrieval
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_search;
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
