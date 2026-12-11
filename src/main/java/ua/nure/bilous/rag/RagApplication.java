package ua.nure.bilous.rag;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.CommandLineRunner;
import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import tools.jackson.databind.ObjectMapper;
import ua.nure.bilous.rag.cli.RagCliController;
import ua.nure.bilous.rag.embedding.CorpusIndexer;
import ua.nure.bilous.rag.evaluation.Lab4Evaluator;
import ua.nure.bilous.rag.evaluation.Lab5Evaluator;
import ua.nure.bilous.rag.evaluation.RetrievalEvaluator;
import ua.nure.bilous.rag.ingestion.FixedSizeChunker;
import ua.nure.bilous.rag.ingestion.IngestionPipeline;
import ua.nure.bilous.rag.ingestion.TextCleaner;
import ua.nure.bilous.rag.retrieval.HybridRetriever;
import ua.nure.bilous.rag.retrieval.SearchHit;

import java.nio.file.Path;
import java.util.List;
import java.util.Map;

@SpringBootApplication
public class RagApplication implements CommandLineRunner {

    private static final String DEFAULT_SOURCE =
            System.getenv().getOrDefault("OPENALEX_SOURCE_PATH", "data/raw/corpus.jsonl");
    private static final String DEFAULT_CHUNKS_OUT = "data/processed/chunks.jsonl";
    private static final String DEFAULT_SUMMARY_OUT = "reports/lab-2/ingestion-summary.json";
    private static final String DEFAULT_EVAL_SET = "tests/eval-set.jsonl";
    private static final String DEFAULT_EVAL_OUT = "reports/lab-3/retrieval-eval-results.json";
    private static final String DEFAULT_LAB4_OUT = "reports/lab-4/lab4-results.json";
    private static final String DEFAULT_GOLD_SET = "tests/gold-set.jsonl";
    private static final String DEFAULT_LAB5_OUT = "reports/lab-5/lab5-results.json";

    private final CorpusIndexer corpusIndexer;
    private final HybridRetriever hybridRetriever;
    private final RetrievalEvaluator retrievalEvaluator;
    private final Lab4Evaluator lab4Evaluator;
    private final Lab5Evaluator lab5Evaluator;
    private final RagCliController cliController;
    private final ObjectMapper objectMapper;

    @Value("${rag.retrieval.hnsw-m:16}")
    private int hnswM;

    @Value("${rag.retrieval.hnsw-ef-construction:64}")
    private int hnswEfConstruction;

    public RagApplication(
            CorpusIndexer corpusIndexer,
            HybridRetriever hybridRetriever,
            RetrievalEvaluator retrievalEvaluator,
            Lab4Evaluator lab4Evaluator,
            Lab5Evaluator lab5Evaluator,
            RagCliController cliController,
            ObjectMapper objectMapper
    ) {
        this.corpusIndexer = corpusIndexer;
        this.hybridRetriever = hybridRetriever;
        this.retrievalEvaluator = retrievalEvaluator;
        this.lab4Evaluator = lab4Evaluator;
        this.lab5Evaluator = lab5Evaluator;
        this.cliController = cliController;
        this.objectMapper = objectMapper;
    }

    public static void main(String[] args) throws Exception {
        if (args.length > 0 && "ingest".equalsIgnoreCase(args[0])) {
            runOfflineIngest(args);
            return;
        }
        SpringApplication.run(RagApplication.class, args);
    }

    private static void runOfflineIngest(String[] args) throws Exception {
        Path source = Path.of(args.length > 1 ? args[1] : DEFAULT_SOURCE);
        Path chunksOut = Path.of(args.length > 2 ? args[2] : DEFAULT_CHUNKS_OUT);
        Path summaryOut = Path.of(args.length > 3 ? args[3] : DEFAULT_SUMMARY_OUT);

        IngestionPipeline pipeline = new IngestionPipeline(
                new TextCleaner(),
                new FixedSizeChunker(200, 0.15),
                new ObjectMapper()
        );
        Map<String, Object> summary = pipeline.run(source, chunksOut, summaryOut, 2024, 100, 0.95, 42L);
        System.out.printf(
                "Ingestion complete: %s cleaned docs -> %s chunks (%s bytes) written to %s%n",
                summary.get("cleaned_documents"),
                summary.get("total_chunks"),
                summary.get("output_chunks_bytes"),
                chunksOut
        );
    }

    @Override
    public void run(String... args) throws Exception {
        if (args.length == 0 || args[0].startsWith("--") || "chat".equalsIgnoreCase(args[0])) {
            cliController.runInteractiveRepl();
            return;
        }
        String cmd = args[0].toLowerCase();
        switch (cmd) {
            case "index" -> {
                Path chunksPath = Path.of(args.length > 1 && !args[1].startsWith("--") ? args[1] : DEFAULT_CHUNKS_OUT);
                Map<String, Object> stats = corpusIndexer.indexChunks(chunksPath, hnswM, hnswEfConstruction);
                System.out.println(objectMapper.writerWithDefaultPrettyPrinter().writeValueAsString(stats));
            }
            case "search" -> {
                if (args.length < 2) {
                    System.err.println("Usage: search \"<query>\" [topK] [--mode=dense|bm25|hybrid]");
                    return;
                }
                String query = args[1];
                int topK = 5;
                String mode = "dense";
                for (int i = 2; i < args.length; i++) {
                    if (args[i].startsWith("--mode=")) {
                        mode = args[i].substring("--mode=".length());
                    } else if (!args[i].startsWith("--")) {
                        topK = Integer.parseInt(args[i]);
                    }
                }
                List<SearchHit> hits = hybridRetriever.retrieve(query, mode, topK);
                System.out.printf("Query: %s (mode=%s, top-%d)%n", query, mode, topK);
                for (SearchHit hit : hits) {
                    String preview = hit.text().length() > 160 ? hit.text().substring(0, 160) + "..." : hit.text();
                    System.out.printf("  [%d] %-16s score=%.4f | %s (%s)%n      %s%n",
                            hit.rank(), hit.chunkId(), hit.score(), hit.title(), hit.publicationDate(), preview);
                }
            }
            case "ask" -> cliController.executeAsk(args);
            case "eval-retrieval" -> {
                Path evalPath = Path.of(args.length > 1 && !args[1].startsWith("--") ? args[1] : DEFAULT_EVAL_SET);
                Path outPath = Path.of(args.length > 2 && !args[2].startsWith("--") ? args[2] : DEFAULT_EVAL_OUT);
                Map<String, Object> results = retrievalEvaluator.runParameterSweep(evalPath, outPath);
                System.out.println("Retrieval evaluation complete. Saved to " + outPath);
                System.out.println(objectMapper.writerWithDefaultPrettyPrinter().writeValueAsString(results.get("experiments")));
            }
            case "eval-lab4" -> {
                Path evalPath = Path.of(args.length > 1 && !args[1].startsWith("--") ? args[1] : DEFAULT_EVAL_SET);
                Path outPath = Path.of(args.length > 2 && !args[2].startsWith("--") ? args[2] : DEFAULT_LAB4_OUT);
                Map<String, Object> results = lab4Evaluator.runLab4Evaluation(evalPath, outPath);
                System.out.println("Lab 4 evaluation complete. Saved to " + outPath);
                System.out.println(objectMapper.writerWithDefaultPrettyPrinter().writeValueAsString(results.get("retriever_comparison_eval_set")));
            }
            case "eval-lab5" -> {
                Path goldPath = Path.of(args.length > 1 && !args[1].startsWith("--") ? args[1] : DEFAULT_GOLD_SET);
                Path outPath = Path.of(args.length > 2 && !args[2].startsWith("--") ? args[2] : DEFAULT_LAB5_OUT);
                Map<String, Object> results = lab5Evaluator.runFullSuite(goldPath, outPath);
                System.out.println("Lab 5 evaluation complete. Saved to " + outPath);
                System.out.println(objectMapper.writerWithDefaultPrettyPrinter().writeValueAsString(results.get("gold_set_summary")));
            }
            default -> System.err.println("Unknown command: " + cmd);
        }
    }
}
