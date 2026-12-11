package ua.nure.bilous.rag.ingestion;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import tools.jackson.databind.ObjectMapper;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class IngestionPipelineTest {

    @Test
    void filtersCleansChunksAndWritesJsonl(@TempDir Path tmp) throws Exception {
        Path raw = tmp.resolve("raw.jsonl");
        String longAbs = "We present a neural network optimization method based on stochastic differential equations. "
                + "The proposed architecture stabilizes gradient flow across deep layers and improves empirical convergence "
                + "on benchmark classification tasks in 2024.";
        Files.writeString(raw, String.join("\n",
                "[\"W1\",\"2024-03-10\",\"Neural Flow\",\"<p>" + longAbs + "</p>\",[]]",
                "[\"W1\",\"2024-03-10\",\"Neural Flow\",\"Duplicate id should be skipped with enough text length for validation. " + longAbs + "\",[]]",
                "[\"W2\",\"2023-11-01\",\"Old Paper\",\"" + longAbs + "\",[]]",
                "[\"W3\",\"2024-04-01\",\"Too Short\",\"Short abstract.\",[]]"
        ));

        Path chunksOut = tmp.resolve("chunks.jsonl");
        Path summaryOut = tmp.resolve("summary.json");

        IngestionPipeline pipeline = new IngestionPipeline(
                new TextCleaner(),
                new FixedSizeChunker(200, 0.15),
                new ObjectMapper()
        );
        Map<String, Object> summary = pipeline.run(raw, chunksOut, summaryOut, 2024, 100, 0.95, 42L);

        assertEquals(1, summary.get("cleaned_documents"));
        assertEquals(1L, summary.get("docs_with_html_cleaned"));
        assertEquals(1L, summary.get("dropped_duplicate_id"));
        assertEquals(1L, summary.get("dropped_missing_or_short"));

        List<String> lines = Files.readAllLines(chunksOut);
        assertEquals(1, lines.size());
        assertTrue(lines.get(0).contains("\"chunk_id\":\"W1#c0\""));
        assertTrue(Files.exists(summaryOut));
    }
}
