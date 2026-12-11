package ua.nure.bilous.rag.ingestion;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

public class FixedSizeChunker {

    private final int chunkSizeWords;
    private final int overlapWords;

    public FixedSizeChunker(int chunkSizeWords, double overlapRatio) {
        if (chunkSizeWords < 1) {
            throw new IllegalArgumentException("chunkSizeWords must be positive");
        }
        if (overlapRatio < 0.0 || overlapRatio >= 1.0) {
            throw new IllegalArgumentException("overlapRatio must be in [0.0, 1.0)");
        }
        this.chunkSizeWords = chunkSizeWords;
        this.overlapWords = (int) Math.round(chunkSizeWords * overlapRatio);
        if (this.overlapWords >= this.chunkSizeWords) {
            throw new IllegalArgumentException("overlapWords must be smaller than chunkSizeWords");
        }
    }

    public int chunkSizeWords() {
        return chunkSizeWords;
    }

    public int overlapWords() {
        return overlapWords;
    }

    public List<DocumentChunk> chunk(CleanedDocument doc) {
        String text = doc.fullText().trim();
        if (text.isEmpty()) {
            return List.of();
        }
        String[] words = text.split("\\s+");
        int step = chunkSizeWords - overlapWords;

        List<String[]> slices = new ArrayList<>();
        if (words.length <= chunkSizeWords) {
            slices.add(words);
        } else {
            int start = 0;
            while (start < words.length) {
                int end = Math.min(start + chunkSizeWords, words.length);
                slices.add(Arrays.copyOfRange(words, start, end));
                if (end == words.length) {
                    break;
                }
                start += step;
            }
        }

        int total = slices.size();
        List<DocumentChunk> chunks = new ArrayList<>(total);
        for (int i = 0; i < total; i++) {
            String[] slice = slices.get(i);
            String chunkText = String.join(" ", slice);
            String chunkId = doc.docId() + "#c" + i;
            chunks.add(new DocumentChunk(
                    chunkId,
                    doc.docId(),
                    i,
                    total,
                    doc.title(),
                    doc.publicationDate(),
                    slice.length,
                    chunkText.length(),
                    chunkText
            ));
        }
        return chunks;
    }
}
