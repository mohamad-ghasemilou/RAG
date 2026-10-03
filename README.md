uv run src/flask_app.py           
uv run src/main.py

-------------------
Question
   ↓
Embedding
   ↓
Qdrant → 20 candidates
   ↓
BGE Reranker → 5 best chunks
   ↓
Context + source metadata
   ↓
OpenRouter LLM
   ↓
Answer
   ↓
Sources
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