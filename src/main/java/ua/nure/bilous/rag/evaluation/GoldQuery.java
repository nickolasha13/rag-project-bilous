package ua.nure.bilous.rag.evaluation;

import com.fasterxml.jackson.annotation.JsonProperty;

import java.util.List;

public record GoldQuery(
        @JsonProperty("query_id") String queryId,
        @JsonProperty("category") String category,
        @JsonProperty("query") String query,
        @JsonProperty("expected_chunk_ids") List<String> expectedChunkIds,
        @JsonProperty("expected_doc_ids") List<String> expectedDocIds,
        @JsonProperty("expected_answer") String expectedAnswer,
        @JsonProperty("expected_keywords") List<String> expectedKeywords
) {
}
