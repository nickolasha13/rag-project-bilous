package ua.nure.bilous.rag.retrieval;

import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;

class HybridRetrieverTest {

    @Test
    void fusesDenseAndBm25WithRrfK60() {
        SearchHit a = new SearchHit(1, "W1#c0", "W1", 0, 1, "T1", "2024-01-01", 0.90, "text a");
        SearchHit b = new SearchHit(2, "W2#c0", "W2", 0, 1, "T2", "2024-01-02", 0.85, "text b");
        SearchHit c = new SearchHit(1, "W3#c0", "W3", 0, 1, "T3", "2024-01-03", 12.0, "text c");

        // W2#c0 appears at rank 2 in dense and rank 2 in bm25 -> 2/(60+2) = 0.032258 > 1/61 = 0.016393
        List<SearchHit> dense = List.of(a, b);
        List<SearchHit> bm25 = List.of(c, b);

        List<SearchHit> fused = HybridRetriever.fuseRrf(dense, bm25, 3, 60);
        assertEquals(3, fused.size());
        assertEquals("W2#c0", fused.get(0).chunkId());
        assertEquals(2.0 / 62.0, fused.get(0).score(), 1e-6);
        // Tie between W1#c0 and W3#c0 (both 1/61) broken deterministically by chunk_id
        assertEquals("W1#c0", fused.get(1).chunkId());
        assertEquals("W3#c0", fused.get(2).chunkId());
    }

    @Test
    void sanitizesPunctuationForBm25() {
        assertEquals("How does BaSFormer work 2024", PgVectorRepository.sanitizeBm25Query("How does BaSFormer work? (2024!)"));
    }
}
