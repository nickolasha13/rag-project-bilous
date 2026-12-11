package ua.nure.bilous.rag.ingestion;

import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class FixedSizeChunkerTest {

    @Test
    void keepsShortDocumentAsSingleChunk() {
        FixedSizeChunker chunker = new FixedSizeChunker(200, 0.15);
        CleanedDocument doc = new CleanedDocument(
                "W100", "2024-05-01", "Short Title",
                "This abstract has far fewer than two hundred words.",
                "Short Title. This abstract has far fewer than two hundred words.",
                false, 65
        );
        List<DocumentChunk> chunks = chunker.chunk(doc);
        assertEquals(1, chunks.size());
        assertEquals("W100#c0", chunks.get(0).chunkId());
        assertEquals(0, chunks.get(0).chunkIndex());
        assertEquals(1, chunks.get(0).chunkCount());
    }

    @Test
    void splitsLongDocumentWithExactFifteenPercentOverlap() {
        FixedSizeChunker chunker = new FixedSizeChunker(200, 0.15);
        assertEquals(30, chunker.overlapWords());

        String text = IntStream.range(0, 410)
                .mapToObj(i -> "w" + i)
                .collect(Collectors.joining(" "));
        CleanedDocument doc = new CleanedDocument("W200", "2024-06-01", "Long", text, text, false, text.length());

        List<DocumentChunk> chunks = chunker.chunk(doc);
        assertEquals(3, chunks.size());
        assertEquals("W200#c0", chunks.get(0).chunkId());
        assertEquals("W200#c1", chunks.get(1).chunkId());
        assertEquals("W200#c2", chunks.get(2).chunkId());
        assertEquals(200, chunks.get(0).wordCount());
        assertEquals(200, chunks.get(1).wordCount());
        assertEquals(70, chunks.get(2).wordCount());

        // Verify 30-word overlap between chunk 0 (w170..w199) and chunk 1 (starts at w170)
        assertTrue(chunks.get(0).text().endsWith("w199"));
        assertTrue(chunks.get(1).text().startsWith("w170 "));
        assertTrue(chunks.get(2).text().startsWith("w340 "));
    }
}
