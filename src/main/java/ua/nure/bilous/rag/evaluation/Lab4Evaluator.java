package ua.nure.bilous.rag.evaluation;

import org.springframework.stereotype.Service;
import tools.jackson.databind.ObjectMapper;
import ua.nure.bilous.rag.generation.RagGeneratorService;
import ua.nure.bilous.rag.generation.RagResponse;
import ua.nure.bilous.rag.retrieval.HybridRetriever;
import ua.nure.bilous.rag.retrieval.PgVectorRepository;
import ua.nure.bilous.rag.retrieval.SearchHit;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

@Service
public class Lab4Evaluator {

    private final PgVectorRepository repository;
    private final HybridRetriever retriever;
    private final RetrievalEvaluator retrievalEvaluator;
    private final RagGeneratorService generator;
    private final ObjectMapper objectMapper;

    public Lab4Evaluator(
            PgVectorRepository repository,
            HybridRetriever retriever,
            RetrievalEvaluator retrievalEvaluator,
            RagGeneratorService generator,
            ObjectMapper objectMapper
    ) {
        this.repository = repository;
        this.retriever = retriever;
        this.retrievalEvaluator = retrievalEvaluator;
        this.generator = generator;
        this.objectMapper = objectMapper;
    }

    public Map<String, Object> runLab4Evaluation(Path evalSetPath, Path outputJsonPath) throws IOException {
        long bm25BuildMs = repository.rebuildBm25Index();
        Map<String, Object> indexStats = repository.getIndexStats();

        List<EvalQuery> queries = retrievalEvaluator.loadEvalSet(evalSetPath);
        List<Map<String, Object>> modeMetrics = new ArrayList<>();
        for (String mode : List.of("dense", "bm25", "hybrid")) {
            modeMetrics.add(evaluateMode(queries, mode));
        }

        // 5 side-by-side Dense vs BM25 vs Hybrid examples (including exact terms & semantic paraphrase)
        List<String> comparisonQueries = List.of(
                "How does EG-NAS prevent premature convergence to local optima in differentiable neural architecture search?",
                "What accuracy does EfficientPS-enhanced ORB feature matching achieve in multi-target scenes with 200 ORB parameters compared to standard ORB?",
                "How do methods avoid relying on only a few tokens in self-attention mechanisms to improve generalization?",
                "Which simulated EEG brain wave bands maximize information transfer and information storage in inhibitory and excitatory neuron populations?",
                "What capacitor-reconfigured compute-in-memory macro accelerates both CNNs and transformers with high TOPS per watt?"
        );
        List<Map<String, Object>> sideBySide = new ArrayList<>();
        for (String q : comparisonQueries) {
            Map<String, Object> item = new LinkedHashMap<>();
            item.put("query", q);
            item.put("dense_top3", compactHits(retriever.denseSearch(q, 3)));
            item.put("bm25_top3", compactHits(retriever.bm25Search(q, 3)));
            item.put("hybrid_top3", compactHits(retriever.hybridSearch(q, 3)));
            sideBySide.add(item);
        }

        // 7 end-to-end RAG generation demonstrations (5 factual, 1 synthesis, 1 out-of-corpus negative)
        List<Map<String, String>> demoPrompts = List.of(
                Map.of("id", "D01", "type", "factual_c0",
                        "query", "How does EG-NAS prevent premature convergence to local optima in differentiable neural architecture search?"),
                Map.of("id", "D02", "type", "factual_c0",
                        "query", "Which neural network architecture predicts plasma disruptions on ADITYA-U fusion time-series data on the fly?"),
                Map.of("id", "D03", "type", "factual_c0",
                        "query", "How does AutoMPQ automate mixed-precision quantization bit-width search using a few-shot adapter?"),
                Map.of("id", "D04", "type", "factual_c0",
                        "query", "How does BaSFormer regularize sparse attention to reduce overfitting in transformers?"),
                Map.of("id", "D05", "type", "factual_c1",
                        "query", "Which simulated EEG brain wave bands maximize information transfer and information storage in inhibitory and excitatory neuron populations?"),
                Map.of("id", "D06", "type", "multi_chunk_synthesis",
                        "query", "What approaches in 2024 neural network studies improve attention diversity or reduce overfitting in transformers?"),
                Map.of("id", "D07", "type", "out_of_corpus_negative",
                        "query", "What are the income tax deduction rules in the French General Tax Code for 2026?")
        );

        List<Map<String, Object>> endToEndDemos = new ArrayList<>();
        for (Map<String, String> demo : demoPrompts) {
            System.out.println("Running end-to-end RAG [" + demo.get("id") + "]: " + demo.get("query"));
            RagResponse resp = generator.ask(demo.get("query"), "hybrid", 5);
            Map<String, Object> entry = new LinkedHashMap<>();
            entry.put("demo_id", demo.get("id"));
            entry.put("query_type", demo.get("type"));
            entry.put("response", resp);
            endToEndDemos.add(entry);
        }

        Map<String, Object> fullReport = new LinkedHashMap<>();
        fullReport.put("bm25_build_ms", bm25BuildMs);
        fullReport.put("index_stats", indexStats);
        fullReport.put("retriever_comparison_eval_set", modeMetrics);
        fullReport.put("side_by_side_examples", sideBySide);
        fullReport.put("end_to_end_rag_demos", endToEndDemos);

        Files.createDirectories(outputJsonPath.getParent());
        Files.writeString(
                outputJsonPath,
                objectMapper.writerWithDefaultPrettyPrinter().writeValueAsString(fullReport),
                StandardCharsets.UTF_8
        );
        return fullReport;
    }

    private Map<String, Object> evaluateMode(List<EvalQuery> queries, String mode) {
        int hit5 = 0;
        int hit10 = 0;
        int docHit5 = 0;
        int docHit10 = 0;
        double mrrSum = 0.0;
        double totalLatencyMs = 0.0;

        // Warm-up
        if (!queries.isEmpty()) {
            retriever.retrieve(queries.get(0).query(), mode, 10);
        }

        for (EvalQuery q : queries) {
            long t0 = System.nanoTime();
            List<SearchHit> hits = retriever.retrieve(q.query(), mode, 10);
            totalLatencyMs += (System.nanoTime() - t0) / 1_000_000.0;

            int cRank = RetrievalEvaluator.findRankByChunkId(hits, q.relevantChunkId());
            int dRank = RetrievalEvaluator.findRankByDocId(hits, q.docId());
            if (cRank > 0 && cRank <= 5) hit5++;
            if (cRank > 0 && cRank <= 10) {
                hit10++;
                mrrSum += 1.0 / cRank;
            }
            if (dRank > 0 && dRank <= 5) docHit5++;
            if (dRank > 0 && dRank <= 10) docHit10++;
        }

        int n = queries.size();
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("mode", mode);
        m.put("queries", n);
        m.put("recall_at_5", round4((double) hit5 / n));
        m.put("recall_at_10", round4((double) hit10 / n));
        m.put("doc_recall_at_5", round4((double) docHit5 / n));
        m.put("doc_recall_at_10", round4((double) docHit10 / n));
        m.put("mrr_at_10", round4(mrrSum / n));
        m.put("hits_at_5", hit5);
        m.put("hits_at_10", hit10);
        m.put("avg_latency_ms", round2(totalLatencyMs / n));
        return m;
    }

    private List<Map<String, Object>> compactHits(List<SearchHit> hits) {
        return hits.stream().map(h -> {
            Map<String, Object> m = new LinkedHashMap<>();
            m.put("rank", h.rank());
            m.put("chunk_id", h.chunkId());
            m.put("score", round4(h.score()));
            m.put("title", h.title());
            return m;
        }).toList();
    }

    private static double round2(double v) {
        return Math.round(v * 100.0) / 100.0;
    }

    private static double round4(double v) {
        return Math.round(v * 10000.0) / 10000.0;
    }
}
