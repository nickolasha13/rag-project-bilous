package ua.nure.bilous.rag.retrieval;

import org.springframework.jdbc.core.BatchPreparedStatementSetter;
import org.springframework.jdbc.core.ConnectionCallback;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.stereotype.Repository;
import ua.nure.bilous.rag.embedding.EmbeddingService;
import ua.nure.bilous.rag.ingestion.DocumentChunk;

import java.sql.PreparedStatement;
import java.sql.ResultSet;
import java.sql.SQLException;
import java.sql.Statement;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

@Repository
public class PgVectorRepository {

    public static final String HNSW_INDEX_NAME = "rag_chunks_embedding_hnsw_idx";
    public static final String BM25_INDEX_NAME = "rag_chunks_bm25_idx";

    private final JdbcTemplate jdbc;

    public PgVectorRepository(JdbcTemplate jdbc) {
        this.jdbc = jdbc;
    }

    public void ensureSchema() {
        jdbc.execute("CREATE EXTENSION IF NOT EXISTS vector");
        jdbc.execute("CREATE EXTENSION IF NOT EXISTS pg_search");
        jdbc.execute("""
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
                )
                """);
    }

    public void truncateChunks() {
        jdbc.execute("TRUNCATE TABLE rag_chunks");
    }

    public void batchUpsert(List<DocumentChunk> chunks, List<float[]> embeddings) {
        if (chunks.size() != embeddings.size()) {
            throw new IllegalArgumentException("chunks and embeddings sizes must match");
        }
        String sql = """
                INSERT INTO rag_chunks (
                    chunk_id, doc_id, chunk_index, chunk_count,
                    title, publication_date, word_count, char_count, text, embedding
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?::vector)
                ON CONFLICT (chunk_id) DO UPDATE SET
                    doc_id = EXCLUDED.doc_id,
                    chunk_index = EXCLUDED.chunk_index,
                    chunk_count = EXCLUDED.chunk_count,
                    title = EXCLUDED.title,
                    publication_date = EXCLUDED.publication_date,
                    word_count = EXCLUDED.word_count,
                    char_count = EXCLUDED.char_count,
                    text = EXCLUDED.text,
                    embedding = EXCLUDED.embedding
                """;
        jdbc.batchUpdate(sql, new BatchPreparedStatementSetter() {
            @Override
            public void setValues(PreparedStatement ps, int i) throws SQLException {
                DocumentChunk c = chunks.get(i);
                ps.setString(1, c.chunkId());
                ps.setString(2, c.docId());
                ps.setInt(3, c.chunkIndex());
                ps.setInt(4, c.chunkCount());
                ps.setString(5, c.title());
                ps.setString(6, c.publicationDate());
                ps.setInt(7, c.wordCount());
                ps.setInt(8, c.charCount());
                ps.setString(9, c.text());
                ps.setString(10, EmbeddingService.toPgVectorLiteral(embeddings.get(i)));
            }

            @Override
            public int getBatchSize() {
                return chunks.size();
            }
        });
    }

    public long rebuildHnswIndex(int m, int efConstruction) {
        long t0 = System.nanoTime();
        jdbc.execute("DROP INDEX IF EXISTS " + HNSW_INDEX_NAME);
        jdbc.execute(String.format(
                "CREATE INDEX %s ON rag_chunks USING hnsw (embedding vector_cosine_ops) WITH (m = %d, ef_construction = %d)",
                HNSW_INDEX_NAME, m, efConstruction
        ));
        jdbc.execute("ANALYZE rag_chunks");
        return (System.nanoTime() - t0) / 1_000_000L;
    }

    public long rebuildBm25Index() {
        long t0 = System.nanoTime();
        jdbc.execute("DROP INDEX IF EXISTS " + BM25_INDEX_NAME);
        jdbc.execute(String.format(
                "CREATE INDEX %s ON rag_chunks USING bm25 (chunk_id, title, text)",
                BM25_INDEX_NAME
        ));
        jdbc.execute("ANALYZE rag_chunks");
        return (System.nanoTime() - t0) / 1_000_000L;
    }

    public List<SearchHit> bm25Search(String rawQuery, int topK) {
        String sanitized = sanitizeBm25Query(rawQuery);
        if (sanitized.isBlank()) {
            return List.of();
        }
        String sql = """
                SELECT chunk_id, doc_id, chunk_index, chunk_count, title, publication_date, text,
                       pdb.score(chunk_id) AS bm25_score
                FROM rag_chunks
                WHERE text ||| ?
                ORDER BY bm25_score DESC
                LIMIT ?
                """;
        List<SearchHit> rawHits = jdbc.query(sql, (rs, rowNum) -> new SearchHit(
                rowNum + 1,
                rs.getString("chunk_id"),
                rs.getString("doc_id"),
                rs.getInt("chunk_index"),
                rs.getInt("chunk_count"),
                rs.getString("title"),
                rs.getString("publication_date"),
                rs.getDouble("bm25_score"),
                rs.getString("text")
        ), sanitized, topK);
        return rawHits;
    }

    public static String sanitizeBm25Query(String rawQuery) {
        if (rawQuery == null) {
            return "";
        }
        return rawQuery.replaceAll("[^\\p{L}\\p{Nd}\\-\\s]", " ")
                .replaceAll("\\s+", " ")
                .trim();
    }

    public List<SearchHit> denseSearch(float[] queryVector, int topK, int efSearch, boolean exactScan) {
        String vecLiteral = EmbeddingService.toPgVectorLiteral(queryVector);
        return jdbc.execute((ConnectionCallback<List<SearchHit>>) conn -> {
            boolean prevAutoCommit = conn.getAutoCommit();
            conn.setAutoCommit(false);
            try {
                try (Statement st = conn.createStatement()) {
                    if (exactScan) {
                        st.execute("SET LOCAL enable_indexscan = off");
                        st.execute("SET LOCAL enable_bitmapscan = off");
                    } else {
                        st.execute("SET LOCAL enable_indexscan = on");
                        st.execute("SET LOCAL hnsw.ef_search = " + efSearch);
                    }
                }
                String sql = """
                        SELECT chunk_id, doc_id, chunk_index, chunk_count, title, publication_date, text,
                               (1.0 - (embedding <=> ?::vector)) AS cosine_similarity
                        FROM rag_chunks
                        ORDER BY embedding <=> ?::vector
                        LIMIT ?
                        """;
                List<SearchHit> hits = new ArrayList<>(topK);
                try (PreparedStatement ps = conn.prepareStatement(sql)) {
                    ps.setString(1, vecLiteral);
                    ps.setString(2, vecLiteral);
                    ps.setInt(3, topK);
                    try (ResultSet rs = ps.executeQuery()) {
                        int rank = 1;
                        while (rs.next()) {
                            hits.add(new SearchHit(
                                    rank++,
                                    rs.getString("chunk_id"),
                                    rs.getString("doc_id"),
                                    rs.getInt("chunk_index"),
                                    rs.getInt("chunk_count"),
                                    rs.getString("title"),
                                    rs.getString("publication_date"),
                                    rs.getDouble("cosine_similarity"),
                                    rs.getString("text")
                            ));
                        }
                    }
                }
                conn.commit();
                return hits;
            } catch (SQLException e) {
                conn.rollback();
                throw e;
            } finally {
                conn.setAutoCommit(prevAutoCommit);
            }
        });
    }

    public Map<String, Object> getIndexStats() {
        Map<String, Object> stats = new LinkedHashMap<>();
        Long count = jdbc.queryForObject("SELECT count(*) FROM rag_chunks", Long.class);
        Long tableBytes = jdbc.queryForObject("SELECT pg_table_size('rag_chunks')", Long.class);
        Long totalBytes = jdbc.queryForObject("SELECT pg_total_relation_size('rag_chunks')", Long.class);
        Long hnswBytes = jdbc.queryForObject(
                "SELECT COALESCE(pg_relation_size(to_regclass('" + HNSW_INDEX_NAME + "')), 0)",
                Long.class
        );
        Long bm25Bytes = jdbc.queryForObject(
                "SELECT COALESCE(pg_relation_size(to_regclass('" + BM25_INDEX_NAME + "')), 0)",
                Long.class
        );
        String tablePretty = jdbc.queryForObject("SELECT pg_size_pretty(pg_table_size('rag_chunks'))", String.class);
        String totalPretty = jdbc.queryForObject("SELECT pg_size_pretty(pg_total_relation_size('rag_chunks'))", String.class);
        String hnswPretty = jdbc.queryForObject(
                "SELECT pg_size_pretty(COALESCE(pg_relation_size(to_regclass('" + HNSW_INDEX_NAME + "')), 0))",
                String.class
        );
        String bm25Pretty = jdbc.queryForObject(
                "SELECT pg_size_pretty(COALESCE(pg_relation_size(to_regclass('" + BM25_INDEX_NAME + "')), 0))",
                String.class
        );

        stats.put("vector_count", count);
        stats.put("dimensions", EmbeddingService.DIMENSIONS);
        stats.put("model_name", EmbeddingService.MODEL_NAME);
        stats.put("table_bytes", tableBytes);
        stats.put("table_size_pretty", tablePretty);
        stats.put("hnsw_index_bytes", hnswBytes);
        stats.put("hnsw_index_size_pretty", hnswPretty);
        stats.put("bm25_index_bytes", bm25Bytes);
        stats.put("bm25_index_size_pretty", bm25Pretty);
        stats.put("total_relation_bytes", totalBytes);
        stats.put("total_relation_size_pretty", totalPretty);
        return stats;
    }
}
