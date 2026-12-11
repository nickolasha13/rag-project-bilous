package ua.nure.bilous.rag.evaluation;

import org.springframework.stereotype.Service;
import tools.jackson.databind.ObjectMapper;
import ua.nure.bilous.rag.embedding.EmbeddingService;
import ua.nure.bilous.rag.retrieval.PgVectorRepository;
import ua.nure.bilous.rag.retrieval.SearchHit;

import java.io.BufferedReader;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

@Service
public class RetrievalEvaluator {

    public record IndexExperimentConfig(
            String name,
            boolean exactScan,
            int m,
            int efConstruction,
            int efSearch
    ) {
    }

    private final EmbeddingService embeddingService;
    private final PgVectorRepository repository;
    private final ObjectMapper objectMapper;

    public RetrievalEvaluator(
            EmbeddingService embeddingService,
            PgVectorRepository repository,
            ObjectMapper objectMapper
    ) {
        this.embeddingService = embeddingService;
        this.repository = repository;
        this.objectMapper = objectMapper;
    }

    public List<EvalQuery> loadEvalSet(Path evalSetJsonl) throws IOException {
        List<EvalQuery> queries = new ArrayList<>();
        try (BufferedReader reader = Files.newBufferedReader(evalSetJsonl, StandardCharsets.UTF_8)) {
            String line;
            while ((line = reader.readLine()) != null) {
                if (!line.isBlank()) {
                    queries.add(objectMapper.readValue(line, EvalQuery.class));
                }
            }
        }
        return queries;
    }

    public Map<String, Object> runParameterSweep(Path evalSetJsonl, Path outputJson) throws IOException {
        List<EvalQuery> evalQueries = loadEvalSet(evalSetJsonl);
        List<float[]> queryVectors = new ArrayList<>(evalQueries.size());
        for (EvalQuery q : evalQueries) {
            queryVectors.add(embeddingService.embed(q.query()));
        }

        List<IndexExperimentConfig> configs = List.of(
                new IndexExperimentConfig("hnsw_low_m4_efc16_efs10", false, 4, 16, 10),
                new IndexExperimentConfig("hnsw_default_m16_efc64_efs40", false, 16, 64, 40),
                new IndexExperimentConfig("hnsw_tuned_m16_efc64_efs80", false, 16, 64, 80),
                new IndexExperimentConfig("hnsw_high_m32_efc128_efs100", false, 32, 128, 100),
                new IndexExperimentConfig("exact_cosine_scan", true, 0, 0, 0)
        );

        List<Map<String, Object>> experiments = new ArrayList<>();
        for (IndexExperimentConfig cfg : configs) {
            long buildMs = 0;
            if (!cfg.exactScan()) {
                buildMs = repository.rebuildHnswIndex(cfg.m(), cfg.efConstruction());
            }
            Map<String, Object> indexStats = repository.getIndexStats();

            // Warm-up query
            if (!queryVectors.isEmpty()) {
                repository.denseSearch(queryVectors.get(0), 10, cfg.efSearch(), cfg.exactScan());
            }

            Map<String, Object> evalResult = evaluateConfig(evalQueries, queryVectors, cfg);
            evalResult.put("hnsw_build_ms", buildMs);
            evalResult.put("hnsw_index_bytes", cfg.exactScan() ? 0L : indexStats.get("hnsw_index_bytes"));
            evalResult.put("hnsw_index_size_pretty", cfg.exactScan() ? "0 bytes (seq scan)" : indexStats.get("hnsw_index_size_pretty"));
            experiments.add(evalResult);
        }

        // Restore balanced/optimal HNSW index (m=16, ef_construction=64) after sweep
        long finalBuildMs = repository.rebuildHnswIndex(16, 64);
        Map<String, Object> finalStats = new LinkedHashMap<>(repository.getIndexStats());
        finalStats.put("hnsw_m", 16);
        finalStats.put("hnsw_ef_construction", 64);
        finalStats.put("hnsw_ef_search_default", 40);
        finalStats.put("hnsw_build_ms", finalBuildMs);

        // Capture 5 sample top-5 CLI searches for the report
        List<Map<String, Object>> sampleSearches = new ArrayList<>();
        for (int i = 0; i < Math.min(5, evalQueries.size()); i++) {
            EvalQuery eq = evalQueries.get(i);
            List<SearchHit> hits = repository.denseSearch(queryVectors.get(i), 5, 40, false);
            Map<String, Object> s = new LinkedHashMap<>();
            s.put("query_id", eq.queryId());
            s.put("query", eq.query());
            s.put("expected_chunk_id", eq.relevantChunkId());
            s.put("top5", hits.stream().map(h -> {
                Map<String, Object> hm = new LinkedHashMap<>();
                hm.put("rank", h.rank());
                hm.put("chunk_id", h.chunkId());
                hm.put("doc_id", h.docId());
                hm.put("score", round4(h.score()));
                hm.put("title", h.title());
                return hm;
            }).toList());
            sampleSearches.add(s);
        }

        Map<String, Object> report = new LinkedHashMap<>();
        report.put("eval_set_path", evalSetJsonl.toString());
        report.put("query_count", evalQueries.size());
        report.put("final_index_stats", finalStats);
        report.put("experiments", experiments);
        report.put("sample_top5_searches", sampleSearches);

        Files.createDirectories(outputJson.getParent());
        Files.writeString(
                outputJson,
                objectMapper.writerWithDefaultPrettyPrinter().writeValueAsString(report),
                StandardCharsets.UTF_8
        );
        return report;
    }

    private Map<String, Object> evaluateConfig(
            List<EvalQuery> queries,
            List<float[]> queryVectors,
            IndexExperimentConfig cfg
    ) {
        int hit5 = 0;
        int hit10 = 0;
        int docHit5 = 0;
        int docHit10 = 0;
        double mrrSum = 0.0;
        List<Double> latenciesMs = new ArrayList<>(queries.size());
        List<Map<String, Object>> missesAt10 = new ArrayList<>();

        for (int i = 0; i < queries.size(); i++) {
            EvalQuery q = queries.get(i);
            long t0 = System.nanoTime();
            List<SearchHit> hits = repository.denseSearch(queryVectors.get(i), 10, cfg.efSearch(), cfg.exactScan());
            double elapsedMs = (System.nanoTime() - t0) / 1_000_000.0;
            latenciesMs.add(elapsedMs);

            int chunkRank = findRankByChunkId(hits, q.relevantChunkId());
            int docRank = findRankByDocId(hits, q.docId());

            if (chunkRank > 0 && chunkRank <= 5) {
                hit5++;
            }
            if (chunkRank > 0 && chunkRank <= 10) {
                hit10++;
                mrrSum += 1.0 / chunkRank;
            } else {
                Map<String, Object> miss = new LinkedHashMap<>();
                miss.put("query_id", q.queryId());
                miss.put("expected_chunk_id", q.relevantChunkId());
                miss.put("doc_rank_in_top10", docRank);
                miss.put("top1_chunk_id", hits.isEmpty() ? null : hits.get(0).chunkId());
                miss.put("top1_score", hits.isEmpty() ? 0.0 : round4(hits.get(0).score()));
                missesAt10.add(miss);
            }
            if (docRank > 0 && docRank <= 5) {
                docHit5++;
            }
            if (docRank > 0 && docRank <= 10) {
                docHit10++;
            }
        }

        Collections.sort(latenciesMs);
        double avgLatency = latenciesMs.stream().mapToDouble(Double::doubleValue).average().orElse(0.0);
        double p95Latency = latenciesMs.isEmpty() ? 0.0 : latenciesMs.get((int) Math.min(latenciesMs.size() - 1, Math.floor(0.95 * latenciesMs.size())));

        int n = queries.size();
        Map<String, Object> res = new LinkedHashMap<>();
        res.put("config_name", cfg.name());
        res.put("exact_scan", cfg.exactScan());
        res.put("m", cfg.m());
        res.put("ef_construction", cfg.efConstruction());
        res.put("ef_search", cfg.efSearch());
        res.put("recall_at_5", round4((double) hit5 / n));
        res.put("recall_at_10", round4((double) hit10 / n));
        res.put("doc_recall_at_5", round4((double) docHit5 / n));
        res.put("doc_recall_at_10", round4((double) docHit10 / n));
        res.put("mrr_at_10", round4(mrrSum / n));
        res.put("hits_at_5", hit5);
        res.put("hits_at_10", hit10);
        res.put("avg_latency_ms", round2(avgLatency));
        res.put("p95_latency_ms", round2(p95Latency));
        res.put("misses_at_10", missesAt10);
        return res;
    }

    public static int findRankByChunkId(List<SearchHit> hits, String targetChunkId) {
        for (int i = 0; i < hits.size(); i++) {
            if (targetChunkId.equals(hits.get(i).chunkId())) {
                return i + 1;
            }
        }
        return -1;
    }

    public static int findRankByDocId(List<SearchHit> hits, String targetDocId) {
        for (int i = 0; i < hits.size(); i++) {
            if (targetDocId.equals(hits.get(i).docId())) {
                return i + 1;
            }
        }
        return -1;
    }

    private static double round2(double v) {
        return Math.round(v * 100.0) / 100.0;
    }

    private static double round4(double v) {
        return Math.round(v * 10000.0) / 10000.0;
    }
}
