package ua.nure.bilous.rag.generation;

import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

public class CitationContractValidator {

    public static final String INSUFFICIENT_MARKER = "INSUFFICIENT_CONTEXT";
    private static final Pattern CHUNK_CITATION_PATTERN = Pattern.compile("\\[([A-Za-z0-9_]+#c\\d+)\\]");

    public enum Status {
        VALID,
        ABSTAINED,
        INVALID_MISSING_CITATIONS,
        INVALID_HALLUCINATED_CITATIONS,
        CONTRACT_FALLBACK
    }

    public record ValidationResult(
            Status status,
            List<String> citedChunkIds,
            List<String> invalidChunkIds,
            String reason
    ) {
        public boolean isAcceptable() {
            return status == Status.VALID || status == Status.ABSTAINED;
        }
    }

    public ValidationResult validate(String modelOutput, Set<String> allowedChunkIds) {
        if (modelOutput == null || modelOutput.isBlank()) {
            return new ValidationResult(
                    Status.INVALID_MISSING_CITATIONS,
                    List.of(),
                    List.of(),
                    "Model returned an empty response."
            );
        }

        Set<String> cited = extractCitations(modelOutput);
        List<String> invalid = new ArrayList<>();
        for (String id : cited) {
            if (!allowedChunkIds.contains(id)) {
                invalid.add(id);
            }
        }

        if (!invalid.isEmpty()) {
            return new ValidationResult(
                    Status.INVALID_HALLUCINATED_CITATIONS,
                    List.copyOf(cited),
                    invalid,
                    "Cited chunk IDs not found in retrieved context: " + invalid
            );
        }

        if (isAbstention(modelOutput)) {
            return new ValidationResult(
                    Status.ABSTAINED,
                    List.copyOf(cited),
                    List.of(),
                    "Model abstained due to insufficient context."
            );
        }

        if (cited.isEmpty()) {
            return new ValidationResult(
                    Status.INVALID_MISSING_CITATIONS,
                    List.of(),
                    List.of(),
                    "Non-abstaining answer must cite at least one retrieved [chunk_id]."
            );
        }

        return new ValidationResult(
                Status.VALID,
                List.copyOf(cited),
                List.of(),
                "All citations validated against retrieved chunks."
        );
    }

    public Set<String> extractCitations(String text) {
        Set<String> ids = new LinkedHashSet<>();
        Matcher m = CHUNK_CITATION_PATTERN.matcher(text);
        while (m.find()) {
            ids.add(m.group(1));
        }
        return ids;
    }

    public boolean isAbstention(String text) {
        return text.trim().toUpperCase().contains(INSUFFICIENT_MARKER);
    }
}
