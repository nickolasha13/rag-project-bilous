package ua.nure.bilous.rag.evaluation;

import com.fasterxml.jackson.annotation.JsonProperty;

public record EvalQuery(
        @JsonProperty("query_id") String queryId,
        @JsonProperty("query") String query,
        @JsonProperty("relevant_chunk_id") String relevantChunkId,
        @JsonProperty("doc_id") String docId
) {
}
