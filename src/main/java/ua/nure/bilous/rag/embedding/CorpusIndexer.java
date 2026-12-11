package ua.nure.bilous.rag.embedding;

import org.springframework.stereotype.Service;
import tools.jackson.databind.ObjectMapper;
import ua.nure.bilous.rag.ingestion.DocumentChunk;
import ua.nure.bilous.rag.retrieval.PgVectorRepository;

import java.io.BufferedReader;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

@Service
public class CorpusIndexer {

    private static final int BATCH_SIZE = 64;

    private final EmbeddingService embeddingService;
    private final PgVectorRepository repository;
    private final ObjectMapper objectMapper;

    public CorpusIndexer(
            EmbeddingService embeddingService,
            PgVectorRepository repository,
            ObjectMapper objectMapper
    ) {
        this.embeddingService = embeddingService;
        this.repository = repository;
        this.objectMapper = objectMapper;
    }

    public Map<String, Object> indexChunks(Path chunksJsonl, int hnswM, int efConstruction) throws IOException {
        repository.ensureSchema();
        repository.truncateChunks();

        List<DocumentChunk> allChunks = new ArrayList<>();
        try (BufferedReader reader = Files.newBufferedReader(chunksJsonl, StandardCharsets.UTF_8)) {
            String line;
            while ((line = reader.readLine()) != null) {
                if (!line.isBlank()) {
                    allChunks.add(objectMapper.readValue(line, DocumentChunk.class));
                }
            }
        }

        long embedStart = System.nanoTime();
        int total = allChunks.size();
        for (int start = 0; start < total; start += BATCH_SIZE) {
            int end = Math.min(start + BATCH_SIZE, total);
            List<DocumentChunk> batch = allChunks.subList(start, end);
            List<String> texts = batch.stream().map(DocumentChunk::text).toList();
            List<float[]> vectors = embeddingService.embedBatch(texts);
            repository.batchUpsert(batch, vectors);
            if (end % 640 == 0 || end == total) {
                long elapsedMs = (System.nanoTime() - embedStart) / 1_000_000L;
                System.out.printf("Indexed %d / %d chunks (%.1f s)%n", end, total, elapsedMs / 1000.0);
            }
        }
        long embedAndInsertMs = (System.nanoTime() - embedStart) / 1_000_000L;

        long indexBuildMs = repository.rebuildHnswIndex(hnswM, efConstruction);
        long bm25BuildMs = repository.rebuildBm25Index();
        Map<String, Object> stats = new LinkedHashMap<>(repository.getIndexStats());
        stats.put("embed_and_insert_ms", embedAndInsertMs);
        stats.put("hnsw_build_ms", indexBuildMs);
        stats.put("bm25_build_ms", bm25BuildMs);
        stats.put("hnsw_m", hnswM);
        stats.put("hnsw_ef_construction", efConstruction);
        return stats;
    }
}
