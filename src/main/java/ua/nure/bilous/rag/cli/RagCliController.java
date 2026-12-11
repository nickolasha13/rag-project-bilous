package ua.nure.bilous.rag.cli;

import org.springframework.stereotype.Component;
import tools.jackson.databind.ObjectMapper;
import ua.nure.bilous.rag.generation.RagGeneratorService;
import ua.nure.bilous.rag.generation.RagResponse;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

@Component
public class RagCliController {

    private final RagGeneratorService generatorService;
    private final ObjectMapper objectMapper;

    public RagCliController(RagGeneratorService generatorService, ObjectMapper objectMapper) {
        this.generatorService = generatorService;
        this.objectMapper = objectMapper;
    }

    public void executeAsk(String[] args) throws IOException {
        if (args.length < 2) {
            System.err.println("Usage: ask \"<query>\" [--mode=hybrid|dense|bm25] [--top-k=5] [--json-out=path.json]");
            return;
        }
        String query = args[1];
        String mode = "hybrid";
        int topK = 5;
        Path jsonOut = null;

        for (int i = 2; i < args.length; i++) {
            String arg = args[i];
            if (arg.startsWith("--mode=")) {
                mode = arg.substring("--mode=".length());
            } else if (arg.startsWith("--top-k=")) {
                topK = Integer.parseInt(arg.substring("--top-k=".length()));
            } else if (arg.startsWith("--json-out=")) {
                jsonOut = Path.of(arg.substring("--json-out=".length()));
            }
        }

        RagResponse response = generatorService.ask(query, mode, topK);
        if (jsonOut != null) {
            if (jsonOut.getParent() != null) {
                Files.createDirectories(jsonOut.getParent());
            }
            Files.writeString(
                    jsonOut,
                    objectMapper.writerWithDefaultPrettyPrinter().writeValueAsString(response),
                    StandardCharsets.UTF_8
            );
            System.out.println("Saved structured JSON response to: " + jsonOut);
        }

        System.out.println("=== RAG Response ===");
        System.out.println("Query     : " + response.query());
        System.out.println("Mode      : " + response.retrievalMode() + " | Model: " + response.model());
        System.out.println("Status    : " + response.status() + " (attempts=" + response.attempts() + ", " + response.latencyMs() + " ms)");
        System.out.println("Citations : " + response.citedChunkIds());
        System.out.println("Retrieved : " + response.retrievedChunkIds());
        System.out.println("Answer    :\n" + response.answer());
    }
}
