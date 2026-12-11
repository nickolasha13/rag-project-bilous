package ua.nure.bilous.rag.ingestion;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class TextCleanerTest {

    private final TextCleaner cleaner = new TextCleaner();

    @Test
    void stripsHtmlTagsAndDecodesEntities() {
        String raw = "Abstract: <jats:p>We propose <i>Adaptive</i> &amp; fast &lt;O(n)&gt; training.</jats:p>";
        assertTrue(cleaner.containsHtmlMarkup(raw));
        String cleaned = cleaner.cleanAbstract(raw);
        assertEquals("We propose Adaptive & fast training.", cleaned);
    }

    @Test
    void stripsDoubleEncodedXmlAbstractTags() {
        String raw = "&lt;abstract&gt;&lt;p&gt;The global robust stability was analyzed.&lt;/p&gt;&lt;/abstract&gt;";
        assertTrue(cleaner.containsHtmlMarkup(raw));
        assertEquals("The global robust stability was analyzed.", cleaner.cleanAbstract(raw));
    }

    @Test
    void normalizesUnicodeAndWhitespace() {
        String raw = "\uFEFF  Neural\u00A0Networks\t\tfor   SDEs\u200B  ";
        assertEquals("Neural Networks for SDEs", cleaner.cleanTitle(raw));
    }

    @Test
    void detectsMostlyAsciiEnglishText() {
        assertTrue(cleaner.isMostlyAsciiEnglish("Deep neural networks achieve high accuracy on benchmarks.", 0.95));
        assertFalse(cleaner.isMostlyAsciiEnglish("Нейронні мережі для розпізнавання зображень", 0.95));
    }
}
