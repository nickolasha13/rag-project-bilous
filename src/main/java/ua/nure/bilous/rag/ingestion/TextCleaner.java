package ua.nure.bilous.rag.ingestion;

import org.jsoup.Jsoup;

import java.text.Normalizer;
import java.util.regex.Pattern;

public class TextCleaner {

    private static final Pattern HTML_TAG_PATTERN = Pattern.compile("<[a-zA-Z/!?][^>]*>");
    private static final Pattern HTML_ENTITY_PATTERN = Pattern.compile("&(?:#\\d+|#x[0-9a-fA-F]+|[a-zA-Z]{2,8});");
    private static final Pattern CONTROL_CHARS = Pattern.compile("[\\p{Cc}\\p{Cf}&&[^\\n\\t]]");
    private static final Pattern MULTI_WHITESPACE = Pattern.compile("\\s+");
    private static final Pattern LEADING_ABSTRACT_PREFIX = Pattern.compile("^(?i)abstract\\s*[:.\\-]?\\s+");

    public boolean containsHtmlMarkup(String raw) {
        if (raw == null || raw.isEmpty()) {
            return false;
        }
        return HTML_TAG_PATTERN.matcher(raw).find() || HTML_ENTITY_PATTERN.matcher(raw).find();
    }

    public String cleanTitle(String raw) {
        if (raw == null) {
            return "";
        }
        String normalized = stripHtmlIterative(normalizeUnicode(raw));
        return collapseWhitespace(normalized);
    }

    public String cleanAbstract(String raw) {
        if (raw == null) {
            return "";
        }
        String normalized = stripHtmlIterative(normalizeUnicode(raw));
        normalized = collapseWhitespace(normalized);
        normalized = LEADING_ABSTRACT_PREFIX.matcher(normalized).replaceFirst("");
        return normalized.trim();
    }

    private String stripHtmlIterative(String text) {
        String current = text;
        for (int pass = 0; pass < 3 && containsHtmlMarkup(current); pass++) {
            String next = Jsoup.parse(current).text();
            if (next.equals(current)) {
                break;
            }
            current = next;
        }
        return current;
    }

    public boolean isMostlyAsciiEnglish(String text, double minAsciiRatio) {
        if (text == null || text.isEmpty()) {
            return false;
        }
        int asciiCount = 0;
        for (int i = 0; i < text.length(); i++) {
            if (text.charAt(i) < 128) {
                asciiCount++;
            }
        }
        return ((double) asciiCount / text.length()) >= minAsciiRatio;
    }

    private String normalizeUnicode(String text) {
        String nfc = Normalizer.normalize(text, Normalizer.Form.NFC);
        nfc = nfc.replace("\uFEFF", "")
                .replace('\u00A0', ' ')
                .replace('\u200B', ' ');
        return CONTROL_CHARS.matcher(nfc).replaceAll(" ");
    }

    private String collapseWhitespace(String text) {
        return MULTI_WHITESPACE.matcher(text).replaceAll(" ").trim();
    }
}
