from retrieval.bm25_retriever import BM25Retriever
# from hybrid_retriever import HybridRetriever

class HybridRetriever:
    def __init__(self, bm25_retriever):
        self.bm25_retriever = bm25_retriever

    def search(
        self,
        question,
        semantic_results,
        top_k=20,
        rrf_k=60,
    ):
        bm25_results = self.bm25_retriever.search(
            question,
            top_k=top_k,
        )

        scores = {}
        documents = {}

        # Semantic ranking
        for rank, result in enumerate(semantic_results, start=1):
            key = (
                result["source"],
                result["chunk_index"],
            )

            scores[key] = scores.get(key, 0.0) + (
                1.0 / (rrf_k + rank)
            )

            documents[key] = result

        # BM25 ranking
        for rank, result in enumerate(bm25_results, start=1):
            key = (
                result["source"],
                result["chunk_index"],
            )

            scores[key] = scores.get(key, 0.0) + (
                1.0 / (rrf_k + rank)
            )

            if key not in documents:
                documents[key] = result

        ranked_keys = sorted(
            scores.keys(),
            key=lambda key: scores[key],
            reverse=True,
        )[:top_k]

        results = []

        for key in ranked_keys:
            result = documents[key]

            results.append(
                {
                    **result,
                    "rrf_score": scores[key],
                }
            )

        return results



bm25 = BM25Retriever()
hybrid = HybridRetriever(bm25)

question = "Who is Captain Ahab?"

# We will replace this with real Qdrant results next.
semantic_results = []

results = hybrid.search(
    question,
    semantic_results,
    top_k=5,
)

for index, result in enumerate(results, start=1):
    print()
    print(f"RESULT {index}")
    print(f"Source: {result['source']}")
    print(f"Chunk: {result['chunk_index']}")
    print(f"RRF score: {result['rrf_score']}")
    print(result["text"][:500])