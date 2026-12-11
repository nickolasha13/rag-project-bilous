package ua.nure.bilous.rag;

import org.springframework.boot.CommandLineRunner;
import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;

@SpringBootApplication
public class RagApplication implements CommandLineRunner {

    public static void main(String[] args) {
        SpringApplication.run(RagApplication.class, args);
    }

    @Override
    public void run(String... args) {
        System.out.println("TRSShI OpenAlex RAG CLI initialized (Lab 1 scaffold).");
    }
}
