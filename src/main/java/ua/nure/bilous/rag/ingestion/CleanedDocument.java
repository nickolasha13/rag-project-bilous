package ua.nure.bilous.rag.ingestion;

public record CleanedDocument(
        String docId,
        String publicationDate,
        String title,
        String abstractText,
        String fullText,
        boolean hadHtml,
        int rawLength
) {
}
