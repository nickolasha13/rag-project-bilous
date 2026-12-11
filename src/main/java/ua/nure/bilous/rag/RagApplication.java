package ua.nure.bilous.rag;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.CommandLineRunner;
import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import tools.jackson.databind.ObjectMapper;
import ua.nure.bilous.rag.embedding.CorpusIndexer;
import ua.nure.bilous.rag.embedding.EmbeddingService;
import ua.nure.bilous.rag.evaluation.RetrievalEvaluator;
import ua.nure.bilous.rag.ingestion.FixedSizeChunker;
import ua.nure.bilous.rag.ingestion.IngestionPipeline;
import ua.nure.bilous.rag.ingestion.TextCleaner;
import ua.nure.bilous.rag.retrieval.PgVectorRepository;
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

    private final CorpusIndexer corpusIndexer;
    private final EmbeddingService embeddingService;
    private final PgVectorRepository pgVectorRepository;
    private final RetrievalEvaluator retrievalEvaluator;
    private final ObjectMapper objectMapper;

    @Value("${rag.retrieval.hnsw-m:16}")
    private int hnswM;

    @Value("${rag.retrieval.hnsw-ef-construction:64}")
    private int hnswEfConstruction;

    @Value("${rag.retrieval.hnsw-ef-search:40}")
    private int hnswEfSearch;

    public RagApplication(
            CorpusIndexer corpusIndexer,
            EmbeddingService embeddingService,
            PgVectorRepository pgVectorRepository,
            RetrievalEvaluator retrievalEvaluator,
            ObjectMapper objectMapper
    ) {
        this.corpusIndexer = corpusIndexer;
        this.embeddingService = embeddingService;
        this.pgVectorRepository = pgVectorRepository;
        this.retrievalEvaluator = retrievalEvaluator;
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
        if (args.length == 0) {
            System.out.println("TRSShI OpenAlex RAG CLI. Commands: ingest | index | search <query> [topK] | eval-retrieval");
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
                    System.err.println("Usage: search \"<query>\" [topK]");
                    return;
                }
                String query = args[1];
                int topK = (args.length >= 3 && !args[2].startsWith("--")) ? Integer.parseInt(args[2]) : 5;
                float[] qVec = embeddingService.embed(query);
                List<SearchHit> hits = pgVectorRepository.denseSearch(qVec, topK, hnswEfSearch, false);
                System.out.printf("Query: %s (top-%d dense cosine, ef_search=%d)%n", query, topK, hnswEfSearch);
                for (SearchHit hit : hits) {
                    String preview = hit.text().length() > 160 ? hit.text().substring(0, 160) + "..." : hit.text();
                    System.out.printf("  [%d] %-16s score=%.4f | %s (%s)%n      %s%n",
                            hit.rank(), hit.chunkId(), hit.score(), hit.title(), hit.publicationDate(), preview);
                }
            }
            case "eval-retrieval" -> {
                Path evalPath = Path.of(args.length > 1 && !args[1].startsWith("--") ? args[1] : DEFAULT_EVAL_SET);
                Path outPath = Path.of(args.length > 2 && !args[2].startsWith("--") ? args[2] : DEFAULT_EVAL_OUT);
                Map<String, Object> results = retrievalEvaluator.runParameterSweep(evalPath, outPath);
                System.out.println("Retrieval evaluation complete. Saved to " + outPath);
                System.out.println(objectMapper.writerWithDefaultPrettyPrinter().writeValueAsString(results.get("experiments")));
            }
            default -> System.err.println("Unknown command: " + cmd + ". Use: ingest | index | search | eval-retrieval");
        }
    }
}
