package ua.nure.bilous.rag;

import org.springframework.boot.CommandLineRunner;
import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import tools.jackson.databind.ObjectMapper;
import ua.nure.bilous.rag.ingestion.FixedSizeChunker;
import ua.nure.bilous.rag.ingestion.IngestionPipeline;
import ua.nure.bilous.rag.ingestion.TextCleaner;

import java.nio.file.Path;
import java.util.Map;

@SpringBootApplication
public class RagApplication implements CommandLineRunner {

    private static final String DEFAULT_SOURCE =
            System.getenv().getOrDefault("OPENALEX_SOURCE_PATH", "data/raw/corpus.jsonl");
    private static final String DEFAULT_CHUNKS_OUT = "data/processed/chunks.jsonl";
    private static final String DEFAULT_SUMMARY_OUT = "reports/lab-2/ingestion-summary.json";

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
    public void run(String... args) {
        System.out.println("TRSShI OpenAlex RAG CLI ready. Supported commands: ingest");
    }
}
