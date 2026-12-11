# TRSShI OpenAlex RAG System (`rag-project-bilous`)

Наскрізний проєкт з лабораторних робіт №1–5 дисципліни **«Технології розроблення програмного забезпечення гібридних систем штучного інтелекту»** (ХНУРЕ, спеціальність F2 «Інженерія програмного забезпечення», група ІПЗм-26-2, Білоус Микола).

## Сценарій використання

Асистент дослідника та магістранта для фактологічного огляду наукової літератури 2024 року в галузі нейронних мереж (тема OpenAlex *Neural Network Fundamentals and Applications*). Користувач передає природномовний запит через CLI, система виконує гібридний пошук за векторним індексом (`pgvector`) та лексичним індексом BM25 (`pg_search`), об'єднує ранжування через Reciprocal Rank Fusion (`k = 60`) і генерує відповідь локальною моделлю з обов'язковими посиланнями на ідентифікатори знайдених чанків (`chunk_id`). За недостатнього контексту система прямо відмовляється від відповіді замість генерації непідтверджених тверджень.

## Корпус даних

- **Джерело:** підмножина OpenAlex Works (IJS filtered AI export), тема *Neural Network Fundamentals and Applications*, англомовні публікації за 2024 рік із непустими анотаціями (`>= 100` символів).
- **Ліцензія:** CC0 1.0 Universal (Public Domain) для метаданих та анотацій OpenAlex.
- **Обсяг:** 4 349 документів (медіанна довжина назви та анотації ~168 слів, 90-й перцентиль ~257 слів, максимум 2 434 слова; 123 документи містять HTML/XML-розмітку).

## Технологічний стек

| Компонент | Обране рішення |
| --- | --- |
| Мова та фреймворк | Java 21 LTS, Spring Boot 4.2.0, Spring AI 2.1.0, Maven |
| Векторне та BM25 сховище | PostgreSQL 18 у Docker (`paradedb/paradedb:latest-pg18`: `pgvector` + `pg_search`) |
| Модель ембедингів | `sentence-transformers/all-MiniLM-L6-v2` (384 виміри, локальний ONNX Runtime у Java через `spring-ai-starter-model-transformers`) |
| Модель генерації | Локальні моделі Ollama: `gemma3:12b` (основна) та `qwen3:14b` (альтернативна) через `spring-ai-starter-model-ollama` |

## Архітектура

Схема взаємодії компонентів збережена у [reports/lab-1/architecture-diagram.png](reports/lab-1/architecture-diagram.png) (Mermaid-джерело у [reports/lab-1/architecture.mmd](reports/lab-1/architecture.mmd)).

![Контекстна архітектурна діаграма RAG-системи](reports/lab-1/architecture-diagram.png)

## Структура репозиторію

```text
.
├── config/
│   ├── application.yml          # Конфігурація Spring Boot 4.2 + Spring AI 2.1 + ParadeDB + Ollama
│   ├── docker-compose.yml       # Контейнер ParadeDB (PostgreSQL 18 + pgvector + pg_search)
│   └── init-db.sql              # Ініціалізація розширень vector та pg_search
├── data/
│   └── processed/chunks.jsonl   # Очищений і чанкований корпус OpenAlex AI 2024 (5 995 чанків)
├── reports/
│   └── lab-1/ .. lab-5/         # Звіти (.docx/.pdf), Data Card, графіки та JSON-журнали експериментів
├── tests/
│   ├── eval-set.jsonl           # Оцінювальний набір ЛР3–ЛР4 (25 пар)
│   └── gold-set.jsonl           # Розширений золотий набір ЛР5 (36 пар)
├── src/
│   └── main/java/ua/nure/bilous/rag/
│       ├── RagApplication.java  # Точка входу CLI-застосунку
│       ├── ingestion/           # Пайплайн прийому, очищення та чанкування даних (ЛР2)
│       ├── embedding/           # Кодування чанків через ONNX Transformers (ЛР3)
│       ├── retrieval/           # Щільний (pgvector), розріджений (pg_search BM25) та RRF-пошук (ЛР3–ЛР4)
│       ├── generation/          # Промптинг, виклик Ollama та валідатор контракту цитат (ЛР4)
│       ├── evaluation/          # Метрики Recall@k, CheckList, метаморфні та security-тести (ЛР3, ЛР5)
│       └── cli/                 # Інтерфейс командного рядка (консоль / JSON) (ЛР3–ЛР4)
├── pom.xml                      # Конфігурація Maven (Java 21, Spring Boot 4.2.0, Spring AI 2.1.0)
└── README.md
```

## Встановлення та запуск середовища

### Передумови

- Java 21 LTS (або новіша JDK із підтримкою `--release 21`)
- Apache Maven 3.9+
- Docker Desktop / Docker Engine із Compose v2
- Ollama (локально встановлений із моделями `gemma3:12b` та `qwen3:14b`)

### Кроки налаштування

1. Клонування репозиторію:
   ```sh
   git clone https://github.com/nickolasha13/rag-project-bilous.git
   cd rag-project-bilous
   ```

2. Запуск бази даних ParadeDB (PostgreSQL 18 + `pgvector` + `pg_search`):
   ```sh
   docker compose -f config/docker-compose.yml up -d
   ```

3. Перевірка локальних моделей Ollama (за потреби завантаження):
   ```sh
   ollama list
   # якщо моделей немає:
   ollama pull gemma3:12b
   ollama pull qwen3:14b
   ```

4. Компіляція та запуск тестів Maven:
   ```sh
   mvn test
   ```

5. Запуск пайплайна прийому, очищення та чанкування даних (ЛР2, офлайн-режим без БД):
   ```sh
   mvn spring-boot:run -Dspring-boot.run.arguments="ingest"
   ```
   Результат зберігається у `data/processed/chunks.jsonl` (4 349 документів -> 5 995 чанків, 7,22 МіБ), а Data Card у [reports/lab-2/data-card.md](reports/lab-2/data-card.md).

6. Індексація корпусу у PostgreSQL (`pgvector` HNSW, `all-MiniLM-L6-v2` ONNX у Java, ЛР3):
   ```sh
   mvn spring-boot:run -Dspring-boot.run.arguments="index --spring.config.additional-location=file:./config/application.yml"
   ```

7. Векторний CLI-пошук (`top-5`, ЛР3):
   ```sh
   mvn spring-boot:run -Dspring-boot.run.arguments="search 'How does BaSFormer regularize sparse attention to reduce overfitting in transformers?' 5 --spring.config.additional-location=file:./config/application.yml"
   ```

8. Оцінювання `Recall@5` / `Recall@10` та підбір параметрів HNSW на `tests/eval-set.jsonl` (ЛР3):
   ```sh
   mvn spring-boot:run -Dspring-boot.run.arguments="eval-retrieval --spring.config.additional-location=file:./config/application.yml"
   ```

9. Інтерактивний режим CLI (запуск без аргументів у терміналі або через Run `RagApplication` в IntelliJ IDEA):
   ```sh
   mvn -q spring-boot:run
   ```
   Після старту з'являється запрошення `rag [hybrid, k=5]> `, куди можна вводити запитання напряму (також підтримуються команди `/search <query>`, `/mode hybrid|dense|bm25`, `/topk <N>`, `/exit`).

10. Одноразовий end-to-end CLI-запит RAG (`hybrid` RRF + Ollama `gemma3:12b` + валідатор цитат, ЛР4):
   ```sh
   mvn spring-boot:run -Dspring-boot.run.arguments="ask 'How does BaSFormer regularize sparse attention to reduce overfitting in transformers?' --mode=hybrid --top-k=5 --json-out=reports/lab-4/sample-cli-output.json"
   ```

11. Порівняння Dense / BM25 (`pg_search`) / Hybrid RRF і прогін 7 демонстраційних RAG-запитів (ЛР4):
   ```sh
   mvn spring-boot:run -Dspring-boot.run.arguments="eval-lab4"
   ```

12. Повне тестування RAG-системи (золотий набір `tests/gold-set.jsonl`, CheckList, метаморфні тести, проби ін'єкції промпта, ЛР5):
   ```sh
   mvn spring-boot:run -Dspring-boot.run.arguments="eval-lab5"
   ```
