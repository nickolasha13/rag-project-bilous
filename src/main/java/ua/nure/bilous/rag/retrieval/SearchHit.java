package ua.nure.bilous.rag.retrieval;

import com.fasterxml.jackson.annotation.JsonProperty;

public record SearchHit(
        @JsonProperty("rank") int rank,
        @JsonProperty("chunk_id") String chunkId,
        @JsonProperty("doc_id") String docId,
        @JsonProperty("chunk_index") int chunkIndex,
        @JsonProperty("chunk_count") int chunkCount,
        @JsonProperty("title") String title,
        @JsonProperty("publication_date") String publicationDate,
        @JsonProperty("score") double score,
        @JsonProperty("text") String text
) {
}
