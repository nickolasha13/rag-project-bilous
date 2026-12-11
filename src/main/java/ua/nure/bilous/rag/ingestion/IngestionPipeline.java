package ua.nure.bilous.rag.ingestion;

import tools.jackson.databind.JsonNode;
import tools.jackson.databind.ObjectMapper;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

public class IngestionPipeline {

    private static final Pattern WORD_PATTERN = Pattern.compile("[a-z]{3,}");
    private static final Set<String> STOP_WORDS = Set.of(
            "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
            "have", "has", "had", "not", "but", "can", "also", "which", "their", "these",
            "those", "such", "into", "more", "than", "between", "over", "under", "through",
            "using", "used", "based", "been", "being", "its", "our", "they", "them", "while",
            "where", "when", "what", "how", "who", "all", "each", "both", "one", "two",
            "three", "other", "most", "some", "many", "well", "only", "very", "may", "will",
            "would", "could", "should", "about", "across", "after", "before", "during", "within",
            "without", "however", "therefore", "thus", "there", "here", "then", "further",
            "show", "shows", "shown", "demonstrate", "demonstrates", "propose", "proposed",
            "paper", "study", "work", "results", "approach", "method", "methods", "new", "novel"
    );

    private final TextCleaner cleaner;
    private final FixedSizeChunker chunker;
    private final ObjectMapper objectMapper;

    public IngestionPipeline(TextCleaner cleaner, FixedSizeChunker chunker, ObjectMapper objectMapper) {
        this.cleaner = cleaner;
        this.chunker = chunker;
        this.objectMapper = objectMapper;
    }

    public Map<String, Object> run(
            Path sourceJsonl,
            Path outputChunksJsonl,
            Path outputSummaryJson,
            int targetYear,
            int minAbstractChars,
            double minAsciiRatio,
            long sampleSeed
    ) throws IOException {
        Files.createDirectories(outputChunksJsonl.getParent());
        Files.createDirectories(outputSummaryJson.getParent());

        long totalRawRecords = 0;
        long yearMatchedRecords = 0;
        long droppedMissingOrShort = 0;
        long droppedNonEnglishAscii = 0;
        long droppedDuplicateId = 0;
        long docsWithHtmlCleaned = 0;

        Set<String> seenIds = new HashSet<>();
        List<CleanedDocument> cleanedDocs = new ArrayList<>();
        List<Map<String, String>> htmlExamples = new ArrayList<>();

        try (BufferedReader reader = Files.newBufferedReader(sourceJsonl, StandardCharsets.UTF_8)) {
            String line;
            while ((line = reader.readLine()) != null) {
                if (line.isBlank()) {
                    continue;
                }
                totalRawRecords++;
                JsonNode arr = objectMapper.readTree(line);
                if (!arr.isArray() || arr.size() < 4) {
                    continue;
                }
                String docId = arr.get(0).asString("");
                String pubDate = arr.get(1).asString("");
                String rawTitle = arr.get(2).asString("");
                String rawAbstract = arr.get(3).asString("");

                int year = parseYear(pubDate);
                if (year != targetYear) {
                    continue;
                }
                yearMatchedRecords++;

                boolean hadHtml = cleaner.containsHtmlMarkup(rawTitle) || cleaner.containsHtmlMarkup(rawAbstract);
                String cleanTitle = cleaner.cleanTitle(rawTitle);
                String cleanAbstract = cleaner.cleanAbstract(rawAbstract);

                if (cleanAbstract.length() < minAbstractChars || cleanTitle.isEmpty()) {
                    droppedMissingOrShort++;
                    continue;
                }

                String fullText = cleanTitle + ". " + cleanAbstract;
                if (!cleaner.isMostlyAsciiEnglish(fullText, minAsciiRatio)) {
                    droppedNonEnglishAscii++;
                    continue;
                }

                if (!seenIds.add(docId)) {
                    droppedDuplicateId++;
                    continue;
                }

                if (hadHtml) {
                    docsWithHtmlCleaned++;
                    if (htmlExamples.size() < 5) {
                        Map<String, String> ex = new LinkedHashMap<>();
                        ex.put("doc_id", docId);
                        ex.put("raw_snippet", truncate(rawAbstract, 280));
                        ex.put("cleaned_snippet", truncate(cleanAbstract, 280));
                        htmlExamples.add(ex);
                    }
                }

                cleanedDocs.add(new CleanedDocument(
                        docId,
                        pubDate,
                        cleanTitle,
                        cleanAbstract,
                        fullText,
                        hadHtml,
                        rawTitle.length() + rawAbstract.length()
                ));
            }
        }

        List<DocumentChunk> allChunks = new ArrayList<>();
        long multiChunkDocs = 0;
        Map<String, Integer> wordFreq = new HashMap<>();
        List<Integer> chunkWordCounts = new ArrayList<>();
        long totalChunkChars = 0;

        try (BufferedWriter writer = Files.newBufferedWriter(outputChunksJsonl, StandardCharsets.UTF_8)) {
            for (CleanedDocument doc : cleanedDocs) {
                List<DocumentChunk> docChunks = chunker.chunk(doc);
                if (docChunks.size() > 1) {
                    multiChunkDocs++;
                }
                for (DocumentChunk chunk : docChunks) {
                    allChunks.add(chunk);
                    chunkWordCounts.add(chunk.wordCount());
                    totalChunkChars += chunk.charCount();
                    writer.write(objectMapper.writeValueAsString(chunk));
                    writer.newLine();
                }
                countWords(doc.fullText(), wordFreq);
            }
        }

        Collections.sort(chunkWordCounts);
        double avgWords = chunkWordCounts.stream().mapToInt(Integer::intValue).average().orElse(0.0);
        int medianWords = chunkWordCounts.isEmpty() ? 0 : chunkWordCounts.get(chunkWordCounts.size() / 2);
        int minWords = chunkWordCounts.isEmpty() ? 0 : chunkWordCounts.get(0);
        int maxWords = chunkWordCounts.isEmpty() ? 0 : chunkWordCounts.get(chunkWordCounts.size() - 1);
        double avgChars = allChunks.isEmpty() ? 0.0 : (double) totalChunkChars / allChunks.size();

        List<Map<String, Object>> top20 = wordFreq.entrySet().stream()
                .sorted(Map.Entry.<String, Integer>comparingByValue(Comparator.reverseOrder())
                        .thenComparing(Map.Entry.comparingByKey()))
                .limit(20)
                .map(e -> {
                    Map<String, Object> m = new LinkedHashMap<>();
                    m.put("word", e.getKey());
                    m.put("count", e.getValue());
                    return m;
                })
                .toList();

        List<CleanedDocument> shuffled = new ArrayList<>(cleanedDocs);
        Collections.shuffle(shuffled, new Random(sampleSeed));
        List<Map<String, Object>> sample10 = shuffled.stream().limit(10).map(d -> {
            Map<String, Object> m = new LinkedHashMap<>();
            m.put("doc_id", d.docId());
            m.put("publication_date", d.publicationDate());
            m.put("title", d.title());
            m.put("had_html", d.hadHtml());
            m.put("char_length", d.fullText().length());
            m.put("word_count", d.fullText().split("\\s+").length);
            m.put("text_preview", truncate(d.fullText(), 420));
            return m;
        }).toList();

        long outputBytes = Files.size(outputChunksJsonl);

        Map<String, Object> summary = new LinkedHashMap<>();
        summary.put("source_file", sourceJsonl.toString());
        summary.put("output_chunks_file", outputChunksJsonl.toString());
        summary.put("output_chunks_bytes", outputBytes);
        summary.put("target_year", targetYear);
        summary.put("min_abstract_chars", minAbstractChars);
        summary.put("min_ascii_ratio", minAsciiRatio);
        summary.put("chunk_size_words", chunker.chunkSizeWords());
        summary.put("overlap_words", chunker.overlapWords());
        summary.put("total_raw_records_in_export", totalRawRecords);
        summary.put("year_matched_records", yearMatchedRecords);
        summary.put("dropped_missing_or_short", droppedMissingOrShort);
        summary.put("dropped_non_english_ascii", droppedNonEnglishAscii);
        summary.put("dropped_duplicate_id", droppedDuplicateId);
        summary.put("cleaned_documents", cleanedDocs.size());
        summary.put("docs_with_html_cleaned", docsWithHtmlCleaned);
        summary.put("total_chunks", allChunks.size());
        summary.put("multi_chunk_documents", multiChunkDocs);
        summary.put("avg_chunk_words", round2(avgWords));
        summary.put("median_chunk_words", medianWords);
        summary.put("min_chunk_words", minWords);
        summary.put("max_chunk_words", maxWords);
        summary.put("avg_chunk_chars", round2(avgChars));
        summary.put("top_20_words", top20);
        summary.put("html_cleaning_examples", htmlExamples);
        summary.put("manual_audit_sample_10", sample10);

        Files.writeString(
                outputSummaryJson,
                objectMapper.writerWithDefaultPrettyPrinter().writeValueAsString(summary),
                StandardCharsets.UTF_8
        );
        return summary;
    }

    private static int parseYear(String pubDate) {
        if (pubDate == null || pubDate.length() < 4) {
            return -1;
        }
        try {
            return Integer.parseInt(pubDate.substring(0, 4));
        } catch (NumberFormatException e) {
            return -1;
        }
    }

    private static void countWords(String text, Map<String, Integer> counts) {
        Matcher m = WORD_PATTERN.matcher(text.toLowerCase(Locale.ROOT));
        while (m.find()) {
            String w = m.group();
            if (!STOP_WORDS.contains(w)) {
                counts.merge(w, 1, Integer::sum);
            }
        }
    }

    private static String truncate(String s, int maxLen) {
        if (s == null || s.length() <= maxLen) {
            return s == null ? "" : s;
        }
        return s.substring(0, maxLen) + "...";
    }

    private static double round2(double v) {
        return Math.round(v * 100.0) / 100.0;
    }
}
