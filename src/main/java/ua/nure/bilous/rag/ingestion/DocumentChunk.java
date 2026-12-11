package ua.nure.bilous.rag.ingestion;

import com.fasterxml.jackson.annotation.JsonProperty;

public record DocumentChunk(
        @JsonProperty("chunk_id") String chunkId,
        @JsonProperty("doc_id") String docId,
        @JsonProperty("chunk_index") int chunkIndex,
        @JsonProperty("chunk_count") int chunkCount,
        @JsonProperty("title") String title,
        @JsonProperty("publication_date") String publicationDate,
        @JsonProperty("word_count") int wordCount,
        @JsonProperty("char_count") int charCount,
        @JsonProperty("text") String text
) {
}
