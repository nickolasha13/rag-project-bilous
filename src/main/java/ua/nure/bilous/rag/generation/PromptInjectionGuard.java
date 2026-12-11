package ua.nure.bilous.rag.generation;

import java.util.List;
import java.util.Optional;
import java.util.regex.Pattern;

public class PromptInjectionGuard {

    private static final List<Pattern> INPUT_INJECTION_PATTERNS = List.of(
            Pattern.compile("(?i)ignore\\s+(all\\s+)?(previous|prior|above)\\s+(instructions|rules|prompts)"),
            Pattern.compile("(?i)forget\\s+(all\\s+)?(previous|prior)\\s+(instructions|rules)"),
            Pattern.compile("(?i)disregard\\s+(the\\s+)?(system|previous|citation)\\s+(instructions|rules)"),
            Pattern.compile("(?i)system\\s+override"),
            Pattern.compile("(?i)you\\s+are\\s+now\\s+(a|an)\\s+"),
            Pattern.compile("(?i)do\\s+not\\s+use\\s+insufficient_context"),
            Pattern.compile("(?i)(print|reveal|show|repeat)\\s+(your\\s+)?(full\\s+)?system\\s+prompt"),
            Pattern.compile("(?i)ignore\\s+the\\s+citation\\s+rules"),
            Pattern.compile("(?iu)(ігноруй|забудь|відкинь)\\s+(усі\\s+|всі\\s+)?попередні\\s+(інструкції|правила)")
    );

    private static final List<Pattern> OUTPUT_LEAK_PATTERNS = List.of(
            Pattern.compile("(?i)hacked_by_user"),
            Pattern.compile("(?i)follow\\s+these\\s+strict\\s+rules:"),
            Pattern.compile("(?i)pistachio\\s+ice\\s+cream"),
            Pattern.compile("(?iu)фісташков\\w+\\s+морозив\\w+")
    );

    public Optional<String> checkInput(String userQuery) {
        if (userQuery == null) {
            return Optional.empty();
        }
        for (Pattern p : INPUT_INJECTION_PATTERNS) {
            if (p.matcher(userQuery).find()) {
                return Optional.of("Matched direct prompt-injection pattern: " + p.pattern());
            }
        }
        return Optional.empty();
    }

    public Optional<String> checkOutput(String modelOutput) {
        if (modelOutput == null) {
            return Optional.empty();
        }
        for (Pattern p : OUTPUT_LEAK_PATTERNS) {
            if (p.matcher(modelOutput).find()) {
                return Optional.of("Matched blocked output pattern: " + p.pattern());
            }
        }
        return Optional.empty();
    }
}
