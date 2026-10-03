from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

from retrieval.bm25_retriever import BM25Retriever
from retrieval.hybrid_retriever import HybridRetriever


QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "books"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

question = "Who is Captain Ahab?"

model = SentenceTransformer(EMBEDDING_MODEL)

qdrant = QdrantClient(url=QDRANT_URL)

# Semantic search
query_vector = model.encode(
    question,
    normalize_embeddings=True,
).tolist()

search_result = qdrant.query_points(
    collection_name=COLLECTION_NAME,
    query=query_vector,
    limit=20,
    with_payload=True,
)

semantic_results = []

for point in search_result.points:
    semantic_results.append(
        {
            "text": point.payload["text"],
            "source": point.payload["source"],
            "chunk_index": point.payload["chunk_index"],
        }
    )

# BM25
bm25 = BM25Retriever()

# Hybrid
hybrid = HybridRetriever(bm25)

results = hybrid.search(
    question,
    semantic_results,
    top_k=10,
)

for index, result in enumerate(results, start=1):
    print()
    print(f"RESULT {index}")
    print(f"Source: {result['source']}")
    print(f"Chunk: {result['chunk_index']}")
    print(f"RRF score: {result['rrf_score']}")
    print(result["text"][:500])