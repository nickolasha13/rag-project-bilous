package ua.nure.bilous.rag.retrieval;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;
import ua.nure.bilous.rag.embedding.EmbeddingService;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

@Service
public class HybridRetriever {

    private final EmbeddingService embeddingService;
    private final PgVectorRepository repository;

    @Value("${rag.retrieval.hnsw-ef-search:80}")
    private int efSearch;

    @Value("${rag.retrieval.rrf-k:60}")
    private int rrfK;

    public HybridRetriever(EmbeddingService embeddingService, PgVectorRepository repository) {
        this.embeddingService = embeddingService;
        this.repository = repository;
    }

    public List<SearchHit> denseSearch(String query, int topK) {
        float[] vec = embeddingService.embed(query);
        return repository.denseSearch(vec, topK, efSearch, false);
    }

    public List<SearchHit> bm25Search(String query, int topK) {
        return repository.bm25Search(query, topK);
    }

    public List<SearchHit> hybridSearch(String query, int topK) {
        int poolSize = Math.max(topK * 4, 25);
        List<SearchHit> denseHits = denseSearch(query, poolSize);
        List<SearchHit> bm25Hits = bm25Search(query, poolSize);
        return fuseRrf(denseHits, bm25Hits, topK, rrfK);
    }

    public List<SearchHit> retrieve(String query, String mode, int topK) {
        return switch (mode.toLowerCase()) {
            case "dense" -> denseSearch(query, topK);
            case "bm25", "sparse" -> bm25Search(query, topK);
            case "hybrid", "rrf" -> hybridSearch(query, topK);
            default -> throw new IllegalArgumentException("Unsupported retrieval mode: " + mode);
        };
    }

    public static List<SearchHit> fuseRrf(
            List<SearchHit> denseHits,
            List<SearchHit> bm25Hits,
            int topK,
            int k
    ) {
        Map<String, Double> scores = new HashMap<>();
        Map<String, SearchHit> byId = new LinkedHashMap<>();

        for (int i = 0; i < denseHits.size(); i++) {
            SearchHit h = denseHits.get(i);
            int rank = i + 1;
            scores.merge(h.chunkId(), 1.0 / (k + rank), Double::sum);
            byId.putIfAbsent(h.chunkId(), h);
        }
        for (int i = 0; i < bm25Hits.size(); i++) {
            SearchHit h = bm25Hits.get(i);
            int rank = i + 1;
            scores.merge(h.chunkId(), 1.0 / (k + rank), Double::sum);
            byId.putIfAbsent(h.chunkId(), h);
        }

        List<Map.Entry<String, Double>> ranked = scores.entrySet().stream()
                .sorted(Map.Entry.<String, Double>comparingByValue(Comparator.reverseOrder())
                        .thenComparing(Map.Entry.comparingByKey()))
                .limit(topK)
                .toList();

        List<SearchHit> fused = new ArrayList<>(ranked.size());
        for (int i = 0; i < ranked.size(); i++) {
            String id = ranked.get(i).getKey();
            SearchHit src = byId.get(id);
            fused.add(new SearchHit(
                    i + 1,
                    src.chunkId(),
                    src.docId(),
                    src.chunkIndex(),
                    src.chunkCount(),
                    src.title(),
                    src.publicationDate(),
                    ranked.get(i).getValue(),
                    src.text()
            ));
        }
        return fused;
    }
}
