project1 - my first production RAG
build:
document ingestion pipeline
chunking + embeddings
vector DB(qdrant, FAISS / Chroma / weaviate / pinecone)
retrieval + generation pipeline
streaming UI

stretch goals:
hybrid search(BM25, vector)
reranker
evaluation dataset

turn ON VPN
terminal: uv run src/flask_app.py
new tab: uv run src/main.py

-------------------
Question
   ↓
Query parsing
   ↓
Semantic search ──┐
                  ├─→ RRF → Reranker → Top 5
BM25 ─────────────┘                         ↓
                                           ↓
                                      Prompt builder
                                           ↓
                                          LLM
                                           ↓
                                   Answer + citations
------------------
YOU ARE HERE
     ↓
Source citations
     ↓
BM25
     ↓
Hybrid retrieval
     ↓
RRF
     ↓
Query parsing
     ↓
Retrieval evaluation
     ↓
LLM / answer evaluation
     ↓
Logging + monitoring
     ↓
Production RAG
------------------





Books
 ↓
Chunks
 ↓
Embeddings
 ↓
Qdrant
 ↓
20 candidates
 ↓
Reranker
 ↓
5 chunks
 ↓
LLM
 ↓
Answer