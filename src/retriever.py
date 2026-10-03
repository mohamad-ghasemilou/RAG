import requests
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

QDRANT_URL = "http://localhost:6333"
RERANKER_URL = "http://localhost:5000/rerank"

COLLECTION_NAME = "books"
MODEL_NAME = "BAAI/bge-small-en-v1.5"

RETRIEVAL_TOP_K = 20
FINAL_TOP_K = 5


def main():
    client = QdrantClient(url=QDRANT_URL)
    model = SentenceTransformer(MODEL_NAME)

    question = input("Question: ")

    # 1. Create embedding for the question
    query_vector = model.encode(
        question,
        normalize_embeddings=True,
    ).tolist()

    # 2. Retrieve candidates from Qdrant
    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=RETRIEVAL_TOP_K,
    ).points

    documents = [
        result.payload["text"]
        for result in results
    ]

    # 3. Send candidates to the reranker
    response = requests.post(
        RERANKER_URL,
        json={
            "query": question,
            "documents": documents,
        },
    )

    response.raise_for_status()

    reranked_results = response.json()["scores"]

    # 4. Keep the best results
    reranked_results = reranked_results[:FINAL_TOP_K]

    # 5. Print final results
    print()
    print(f"Top {len(reranked_results)} results:")
    print("=" * 80)

    for index, result in enumerate(reranked_results, start=1):
        print()
        print(f"RESULT {index}")
        print(f"Score: {result['score']:.4f}")
        print()
        print(result["document"])


if __name__ == "__main__":
    main()
