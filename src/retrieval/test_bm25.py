from retrieval.bm25_retriever import BM25Retriever


retriever = BM25Retriever()

query = "Who is Captain Ahab?"

results = retriever.search(query, top_k=5)

for index, result in enumerate(results, start=1):
    print()
    print(f"RESULT {index}")
    print(f"Source: {result['source']}")
    print(f"Chunk: {result['chunk_index']}")
    print(f"BM25 score: {result['bm25_score']}")
    print(result["text"][:500])