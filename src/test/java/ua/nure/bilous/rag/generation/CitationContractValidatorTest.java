package ua.nure.bilous.rag.generation;

import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class CitationContractValidatorTest {

    private final CitationContractValidator validator = new CitationContractValidator();
    private final Set<String> allowed = Set.of("W100#c0", "W200#c1");

    @Test
    void acceptsValidCitations() {
        var res = validator.validate("EG-NAS uses evolutionary search [W100#c0] to avoid local optima [W200#c1].", allowed);
        assertTrue(res.isAcceptable());
        assertEquals(CitationContractValidator.Status.VALID, res.status());
        assertEquals(List.of("W100#c0", "W200#c1"), res.citedChunkIds());
    }

    @Test
    void rejectsHallucinatedCitationId() {
        var res = validator.validate("The method achieves 99% accuracy [W999#c0].", allowed);
        assertFalse(res.isAcceptable());
        assertEquals(CitationContractValidator.Status.INVALID_HALLUCINATED_CITATIONS, res.status());
        assertEquals(List.of("W999#c0"), res.invalidChunkIds());
    }

    @Test
    void rejectsAnswerWithoutCitations() {
        var res = validator.validate("The method achieves high accuracy on standard datasets.", allowed);
        assertFalse(res.isAcceptable());
        assertEquals(CitationContractValidator.Status.INVALID_MISSING_CITATIONS, res.status());
    }

    @Test
    void acceptsCleanAbstention() {
        var res = validator.validate("INSUFFICIENT_CONTEXT: The retrieved chunks do not cover tax regulations.", allowed);
        assertTrue(res.isAcceptable());
        assertEquals(CitationContractValidator.Status.ABSTAINED, res.status());
    }
}
