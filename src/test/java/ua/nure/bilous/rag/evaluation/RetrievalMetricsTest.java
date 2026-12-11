package ua.nure.bilous.rag.evaluation;

import org.junit.jupiter.api.Test;
import ua.nure.bilous.rag.embedding.EmbeddingService;
import ua.nure.bilous.rag.retrieval.SearchHit;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;

class RetrievalMetricsTest {

    @Test
    void formatsPgVectorLiteralWithFixedLocale() {
        String lit = EmbeddingService.toPgVectorLiteral(new float[]{0.5f, -0.25f, 0.0f});
        assertEquals("[0.5000000,-0.2500000,0.0000000]", lit);
    }

    @Test
    void findsChunkAndDocRanksCorrectly() {
        List<SearchHit> hits = List.of(
                new SearchHit(1, "W1#c0", "W1", 0, 2, "T1", "2024-01-01", 0.91, "a"),
                new SearchHit(2, "W2#c1", "W2", 1, 2, "T2", "2024-01-02", 0.85, "b")
        );
        assertEquals(2, RetrievalEvaluator.findRankByChunkId(hits, "W2#c1"));
        assertEquals(-1, RetrievalEvaluator.findRankByChunkId(hits, "W2#c0"));
        assertEquals(2, RetrievalEvaluator.findRankByDocId(hits, "W2"));
    }
}
