# Project 1 — Production RAG

A production-style Retrieval-Augmented Generation (RAG) system built from scratch.

The project demonstrates a complete RAG pipeline:

```text
Documents
    ↓
Document Loader
    ↓
Chunking
    ↓
Embeddings
    ↓
Vector Database
    ↓
Hybrid Retrieval
    ↓
Reranking
    ↓
LLM
    ↓
Grounded Answer + Sources
```

The system uses a collection of **15 Project Gutenberg books** as its knowledge base.

---

## What This Project Demonstrates

This project covers the main components of a modern RAG system:

* Document ingestion
* Document cleaning
* Paragraph-aware chunking
* Text embeddings
* Vector search
* Keyword search with BM25
* Hybrid retrieval
* Reciprocal Rank Fusion (RRF)
* Neural reranking
* Prompt construction
* Grounded generation
* Source citations
* Streaming LLM responses
* FastAPI
* Server-Sent Events (SSE)
* Dockerized Qdrant
* Request and latency logging
* Evaluation dataset

---

# Architecture

## Complete RAG Pipeline

```text
                    ┌──────────────────┐
                    │    Documents     │
                    │ 15 Gutenberg     │
                    │      books       │
                    └────────┬─────────┘
                             ↓
                    ┌──────────────────┐
                    │  Document Loader │
                    └────────┬─────────┘
                             ↓
                    ┌──────────────────┐
                    │     Chunking     │
                    │ 500 words       │
                    │ 50 overlap      │
                    └────────┬─────────┘
                             ↓
                    ┌──────────────────┐
                    │    Embeddings    │
                    └────────┬─────────┘
                             ↓
                    ┌──────────────────┐
                    │     Qdrant       │
                    │  Vector Database │
                    └────────┬─────────┘
                             ↓
                         Question
                             ↓
                    ┌──────────────────┐
                    │ Query Processing │
                    └────────┬─────────┘
                             ↓
              ┌──────────────┴──────────────┐
              ↓                             ↓
        ┌───────────┐                 ┌───────────┐
        │  Qdrant   │                 │   BM25    │
        │  Semantic │                 │ Keyword   │
        │   Search  │                 │   Search  │
        └─────┬─────┘                 └─────┬─────┘
              │                             │
              └──────────────┬──────────────┘
                             ↓
                    ┌──────────────────┐
                    │       RRF        │
                    │ Rank Fusion      │
                    └────────┬─────────┘
                             ↓
                         Top 20
                             ↓
                    ┌──────────────────┐
                    │    Reranker      │
                    └────────┬─────────┘
                             ↓
                          Top 3
                             ↓
                    ┌──────────────────┐
                    │       LLM        │
                    └────────┬─────────┘
                             ↓
                    Grounded Answer
                             +
                         Citations
```

---

# Document Pipeline

The document pipeline prepares the knowledge base before querying.

```text
Gutenberg Books
      ↓
Download
      ↓
Load
      ↓
Clean
      ↓
Chunk
      ↓
Embed
      ↓
Qdrant
```

## Corpus

The project currently uses 15 Project Gutenberg books:

| ID    | Book                              |
| ----- | --------------------------------- |
| 1342  | Pride and Prejudice               |
| 2701  | Moby Dick                         |
| 1661  | The Adventures of Sherlock Holmes |
| 84    | Frankenstein                      |
| 11    | Alice's Adventures in Wonderland  |
| 98    | A Tale of Two Cities              |
| 345   | Dracula                           |
| 74    | The Adventures of Tom Sawyer      |
| 76    | Adventures of Huckleberry Finn    |
| 5200  | Metamorphosis                     |
| 16328 | Beowulf                           |
| 1232  | The Prince                        |
| 2600  | War and Peace                     |
| 1184  | The Count of Monte Cristo         |
| 4300  | Ulysses                           |

The books are downloaded into:

```text
data/
└── documents/
    ├── 1342.txt
    ├── 2701.txt
    ├── 1661.txt
    └── ...
```

---

# Project Structure

```text
rag/
│
├── data/
│   ├── documents/
│   │   ├── 1342.txt
│   │   ├── 2701.txt
│   │   └── ...
│   │
│   └── embeddings/
│       ├── vectors.npy
│       └── metadata.npy
│
├── src/
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── download_books.py
│   │   ├── loader.py
│   │   ├── chunker.py
│   │   └── embedder.py
│   │
│   ├── retrieval/
│   │   ├── __init__.py
│   │   ├── bm25.py
│   │   ├── hybrid.py
│   │   ├── query_parser.py
│   │   └── reranker.py
│   │
│   ├── generation/
│   │   ├── __init__.py
│   │   └── llm.py
│   │
│   ├── pipeline/
│   │   ├── __init__.py
│   │   └── rag.py
│   │
│   ├── core/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   └── logger.py
│   │
│   ├── static/
│   │   └── index.html
│   │
│   ├── api.py
│   └── main.py
│
├── evaluation/
│   └── ...
│
├── .env
├── pyproject.toml
├── uv.lock
└── README.md
```

The structure separates the system by responsibility:

* `ingestion` — preparing documents
* `retrieval` — finding relevant documents
* `generation` — communicating with the LLM
* `pipeline` — orchestrating the RAG process
* `core` — shared configuration and infrastructure
* `static` — browser UI
* `evaluation` — RAG evaluation data

---

# Requirements

* Python 3.12+
* `uv`
* Docker
* Git
* Internet connection
* OpenRouter API key

---

# Installation

Clone the repository:

```text
git clone <repository-url>
cd rag
```

Install dependencies:

```text
uv sync
```

---

# 1. Start Qdrant

Qdrant is used as the vector database.

Start it with Docker:

```text
docker run -d \
  --name qdrant \
  -p 6333:6333 \
  -p 6334:6334 \
  -v qdrant_data:/qdrant/storage \
  qdrant/qdrant
```

Verify that Qdrant is running:

```text
curl http://localhost:6333/collections
```

The response should contain the `books` collection after indexing.

---

# 2. Download the Books

The Gutenberg downloader is located at:

```text
src/ingestion/download_books.py
```

Run:

```text
uv run src/ingestion/download_books.py
```

The books will be stored in:

```text
data/documents/
```

---

# 3. Build the Index

The ingestion pipeline performs:

```text
Documents
    ↓
Loader
    ↓
Chunker
    ↓
Embeddings
    ↓
Qdrant
```

The current corpus produces approximately:

```text
15 books
↓
5,645 chunks
↓
384-dimensional embeddings
↓
Qdrant
```

Run the project's ingestion/indexing scripts to generate the embeddings and populate Qdrant.

---

# 4. Configure the LLM API

Create `.env`:

```text
OPENROUTER_API_KEY=your_api_key_here
```

The application uses the OpenAI-compatible API interface.

---

# 5. Start the Reranker

The reranker runs as a local Flask service on port `5000`.

Start it with:

```text
uv run src/flask_app.py
```

Verify that it is ready:

```text
curl http://localhost:5000/.well-known/ready
```

Expected response:

```text
Ready
```

The reranker exposes:

```text
POST /rerank
```

It receives a query and candidate documents and returns relevance scores.

---

# 6. Run the RAG Application

For terminal-based interaction:

```text
uv run src/main.py
```

The application asks:

```text
Question:
```

For example:

```text
Who is Captain Ahab?
```

The pipeline performs:

```text
Question
   ↓
Semantic Search
   ↓
BM25 Search
   ↓
RRF
   ↓
Top 20
   ↓
Reranking
   ↓
Top 3
   ↓
LLM
   ↓
Answer
```

---

# 7. Streaming API

The project also exposes the RAG pipeline through FastAPI.

Start the API:

```text
uv run uvicorn src.api:app --reload --port 8000
```

Check the API:

```text
curl http://localhost:8000/health
```

Expected response:

```text
{"status":"ok"}
```

---

# 8. Browser UI

Open:

```text
http://localhost:8000
```

The browser UI sends the question to the FastAPI endpoint:

```text
GET /ask?question=...
```

The response uses **Server-Sent Events (SSE)**.

The server sends:

```text
sources
   ↓
token
   ↓
token
   ↓
token
   ↓
...
```

The browser renders the answer incrementally as tokens arrive.

---

# Hybrid Search

The project combines two retrieval strategies.

## Semantic Search

Qdrant searches using embedding similarity.

This helps retrieve documents based on **meaning**, even when the exact words are different.

Example:

```text
Question:
Why does Ahab pursue Moby Dick?
```

Semantic search can find passages discussing Ahab's obsession even if they don't contain the exact wording of the question.

## BM25

BM25 provides keyword-based retrieval.

This is useful for:

* Names
* Characters
* Places
* Exact terminology
* Rare words

For example:

```text
Captain Ahab
```

BM25 can strongly benefit from the exact occurrence of:

```text
Ahab
```

---

# Reciprocal Rank Fusion

The semantic and BM25 results are combined using **Reciprocal Rank Fusion (RRF)**.

Conceptually:

```text
Semantic Results
       +
BM25 Results
       ↓
      RRF
       ↓
Combined Ranking
```

The system retrieves the top 20 candidates before reranking.

---

# Reranking

The top 20 hybrid results are passed to a neural reranker.

```text
Hybrid Retrieval
      ↓
    20 docs
      ↓
   Reranker
      ↓
     3 docs
```

The reranker evaluates the relevance of each document to the question.

Only the top 3 documents are passed to the LLM.

Reducing the context from 5 documents to 3 significantly reduced generation latency during testing.

---

# Grounded Generation

The LLM receives only the retrieved passages.

The prompt instructs it to:

1. Use only the provided sources.
2. Cite factual claims.
3. Use `[1]`, `[2]`, `[3]` citation format.
4. Never invent citation numbers.
5. Avoid outside knowledge.
6. Say:

```text
I don't know based on the provided sources.
```

when the retrieved sources do not contain enough information.

Example:

```text
Captain Ahab is the captain of the Pequod. [1]

He is obsessed with pursuing Moby Dick. [2]
```

This makes the answer traceable to the retrieved context.

---

# Streaming

The generation layer supports streaming responses.

Instead of waiting for the entire answer:

```text
LLM
 ↓
Complete answer
 ↓
Browser
```

the application streams the response:

```text
LLM
 ↓
Token
 ↓
Token
 ↓
Token
 ↓
Token
 ↓
Browser
```

This allows the user to see the answer while it is being generated.

---

# Observability

The application logs important timing information.

Example:

```text
embedding=12.31ms | qdrant=3.21ms | results=20
semantic_search=15.52ms | hybrid_search=42.17ms | results=20
reranker=2053.76ms | input=20 | output=3
llm_first_token=3020.51ms
llm_stream=9230.44ms | output_chunks=...
request_finished | total=11400.12ms | sources=3
```

This makes it possible to identify which part of the pipeline is responsible for latency.

---

# Evaluation

The project includes an evaluation dataset for testing retrieval quality.

Evaluation questions can be used to measure:

* Retrieval relevance
* Citation correctness
* Groundedness
* Answer quality
* Failure cases

The goal is to evaluate the RAG system with repeatable questions instead of relying only on manual testing.

---

# Current Features

* [x] Document ingestion
* [x] Gutenberg book downloader
* [x] Document cleaning
* [x] Paragraph-aware chunking
* [x] Embeddings
* [x] Qdrant vector database
* [x] Semantic retrieval
* [x] BM25 retrieval
* [x] Hybrid retrieval
* [x] Reciprocal Rank Fusion
* [x] Neural reranking
* [x] Grounded prompting
* [x] Source citations
* [x] Streaming generation
* [x] FastAPI API
* [x] Server-Sent Events
* [x] Browser UI
* [x] Request logging
* [x] Latency logging
* [x] Evaluation dataset

---

# What This Project Demonstrates

This project is designed to demonstrate practical understanding of a complete RAG system rather than simply calling a RAG framework.

The implementation covers the full path:

```text
Raw Documents
     ↓
Ingestion
     ↓
Chunking
     ↓
Embeddings
     ↓
Vector Database
     ↓
Semantic Retrieval
     +
Keyword Retrieval
     ↓
RRF
     ↓
Reranking
     ↓
Context Construction
     ↓
LLM
     ↓
Grounded Answer
     ↓
Streaming API
     ↓
Browser
```

The main focus is understanding what happens at every stage and how the individual components work together.
