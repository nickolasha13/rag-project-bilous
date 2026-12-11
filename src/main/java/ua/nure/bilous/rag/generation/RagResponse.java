package ua.nure.bilous.rag.generation;

import com.fasterxml.jackson.annotation.JsonProperty;

import java.util.List;

public record RagResponse(
        @JsonProperty("query") String query,
        @JsonProperty("retrieval_mode") String retrievalMode,
        @JsonProperty("model") String model,
        @JsonProperty("status") String status,
        @JsonProperty("attempts") int attempts,
        @JsonProperty("latency_ms") long latencyMs,
        @JsonProperty("answer") String answer,
        @JsonProperty("cited_chunk_ids") List<String> citedChunkIds,
        @JsonProperty("retrieved_chunk_ids") List<String> retrievedChunkIds,
        @JsonProperty("validation_note") String validationNote
) {
}
