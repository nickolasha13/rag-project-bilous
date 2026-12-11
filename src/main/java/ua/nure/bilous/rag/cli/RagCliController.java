package ua.nure.bilous.rag.cli;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;
import tools.jackson.databind.ObjectMapper;
import ua.nure.bilous.rag.generation.RagGeneratorService;
import ua.nure.bilous.rag.generation.RagResponse;
import ua.nure.bilous.rag.retrieval.HybridRetriever;
import ua.nure.bilous.rag.retrieval.SearchHit;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

@Component
public class RagCliController {

    private final RagGeneratorService generatorService;
    private final HybridRetriever hybridRetriever;
    private final ObjectMapper objectMapper;

    @Value("${spring.ai.ollama.chat.options.model:gemma3:12b}")
    private String modelName;

    @Value("${rag.retrieval.top-k:5}")
    private int defaultTopK;

    public RagCliController(
            RagGeneratorService generatorService,
            HybridRetriever hybridRetriever,
            ObjectMapper objectMapper
    ) {
        this.generatorService = generatorService;
        this.hybridRetriever = hybridRetriever;
        this.objectMapper = objectMapper;
    }

    public void executeAsk(String[] args) throws IOException {
        if (args.length < 2) {
            System.err.println("Usage: ask \"<query>\" [--mode=hybrid|dense|bm25] [--top-k=5] [--json-out=path.json]");
            return;
        }
        String query = args[1];
        String mode = "hybrid";
        int topK = defaultTopK;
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

        printResponse(response);
    }

    public void runInteractiveRepl() throws IOException {
        String mode = "hybrid";
        int topK = defaultTopK;

        System.out.println();
        System.out.println("============================================================");
        System.out.println("  TRSShI OpenAlex RAG Interactive CLI");
        System.out.printf("  Model: %s | Mode: %s | Top-K: %d%n", modelName, mode, topK);
        System.out.println("  Enter a question, or use commands:");
        System.out.println("    /search <query>         - retrieval only (no LLM)");
        System.out.println("    /mode hybrid|dense|bm25 - switch retrieval mode");
        System.out.println("    /topk <N>               - set number of chunks");
        System.out.println("    /exit                   - quit");
        System.out.println("============================================================");

        BufferedReader reader = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8));
        while (true) {
            System.out.print("\nrag [" + mode + ", k=" + topK + "]> ");
            System.out.flush();
            String line = reader.readLine();
            if (line == null) {
                break;
            }
            String input = line.trim();
            if (input.isEmpty()) {
                continue;
            }
            if ("/exit".equalsIgnoreCase(input) || "/quit".equalsIgnoreCase(input) || "exit".equalsIgnoreCase(input)) {
                System.out.println("Bye!");
                break;
            }
            if (input.startsWith("/mode ")) {
                String nextMode = input.substring("/mode ".length()).trim().toLowerCase();
                if (List.of("hybrid", "dense", "bm25").contains(nextMode)) {
                    mode = nextMode;
                    System.out.println("Retrieval mode set to: " + mode);
                } else {
                    System.out.println("Unknown mode. Use: hybrid, dense, or bm25");
                }
                continue;
            }
            if (input.startsWith("/topk ")) {
                try {
                    int k = Integer.parseInt(input.substring("/topk ".length()).trim());
                    if (k > 0 && k <= 20) {
                        topK = k;
                        System.out.println("Top-K set to: " + topK);
                    } else {
                        System.out.println("Top-K must be between 1 and 20.");
                    }
                } catch (NumberFormatException e) {
                    System.out.println("Invalid integer for /topk.");
                }
                continue;
            }
            if (input.startsWith("/search ")) {
                String q = input.substring("/search ".length()).trim();
                List<SearchHit> hits = hybridRetriever.retrieve(q, mode, topK);
                System.out.printf("Retrieved top-%d chunks (mode=%s):%n", hits.size(), mode);
                for (SearchHit hit : hits) {
                    String preview = hit.text().length() > 160 ? hit.text().substring(0, 160) + "..." : hit.text();
                    System.out.printf("  [%d] %-16s score=%.4f | %s (%s)%n      %s%n",
                            hit.rank(), hit.chunkId(), hit.score(), hit.title(), hit.publicationDate(), preview);
                }
                continue;
            }
            if ("/help".equalsIgnoreCase(input)) {
                System.out.println("Commands: /search <query> | /mode hybrid|dense|bm25 | /topk <N> | /exit");
                continue;
            }

            try {
                RagResponse response = generatorService.ask(input, mode, topK);
                printResponse(response);
            } catch (Exception e) {
                System.err.println("Error processing query: " + e.getMessage());
            }
        }
    }

    private void printResponse(RagResponse response) {
        System.out.println("=== RAG Response ===");
        System.out.println("Mode      : " + response.retrievalMode() + " | Model: " + response.model());
        System.out.println("Status    : " + response.status() + " (attempts=" + response.attempts() + ", " + response.latencyMs() + " ms)");
        System.out.println("Citations : " + response.citedChunkIds());
        System.out.println("Retrieved : " + response.retrievedChunkIds());
        System.out.println("Answer    :\n" + response.answer());
    }
}
