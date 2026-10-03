import json

from retrieval.bm25_retriever import BM25Retriever
from retrieval.hybrid_retriever import HybridRetriever


TOP_K = 20


def is_relevant(result, relevant_chunks):
    for relevant in relevant_chunks:
        if (
            result["source"] == relevant["source"]
            and result["chunk_index"] == relevant["chunk_index"]
        ):
            return True

    return False


def recall_at_k(results, relevant_chunks):
    for result in results:
        if is_relevant(result, relevant_chunks):
            return 1.0

    return 0.0


def evaluate():
    with open("data/evaluation.json", "r") as file:
        dataset = json.load(file)

    bm25 = BM25Retriever()
    hybrid = HybridRetriever(bm25)

    scores = []

    for item in dataset:
        question = item["question"]
        relevant_chunks = item["relevant"]

        results = bm25.search(
            question,
            top_k=TOP_K,
        )

        score = recall_at_k(
            results,
            relevant_chunks,
        )

        scores.append(score)

        print()
        print("Question:", question)
        print("Recall@20:", score)

    recall = sum(scores) / len(scores)

    print()
    print("=" * 40)
    print(f"Recall@{TOP_K}: {recall:.2%}")
    print("=" * 40)


if __name__ == "__main__":
    evaluate()