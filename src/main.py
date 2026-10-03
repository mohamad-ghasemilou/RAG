import os

import requests
from dotenv import load_dotenv
from openai import OpenAI
from openai.types.chat import ChatCompletionUserMessageParam
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

load_dotenv()

QDRANT_URL = "http://localhost:6333"
RERANKER_URL = "http://localhost:5000/rerank"

COLLECTION_NAME = "books"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

RETRIEVAL_TOP_K = 20
FINAL_TOP_K = 5

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
)
# client = OpenAI(
#     base_url="http://localhost:11434/v1",
#     api_key="ollama",
# )

def retrieve(question, model, qdrant):
    query_vector = model.encode(
        question,
        normalize_embeddings=True,
    ).tolist()

    results = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=RETRIEVAL_TOP_K,
    ).points

    return results


def rerank(question, results):
    documents = [
        result.payload["text"]
        for result in results
    ]

    response = requests.post(
        RERANKER_URL,
        json={
            "query": question,
            "documents": documents,
        },
    )

    response.raise_for_status()
    reranked = response.json()["scores"][:FINAL_TOP_K]

    final_results = []

    for item in reranked:
        document = item["document"]

        original_result = next(
            result
            for result in results
            if result.payload["text"] == document
        )

        final_results.append(
            {
                "text": document,
                "score": item["score"],
                "source": original_result.payload["source"],
                "chunk_index": original_result.payload["chunk_index"],
            }
        )

    return final_results


def generate_answer(question, results):
    sources = []

    for index, result in enumerate(results, start=1):
        sources.append(
            f"""
SOURCE [{index}]
Book: {result["source"]}
Chunk: {result["chunk_index"]}

{result["text"]}
"""
        )

    context = "\n".join(sources)

    prompt = f"""
You are a question-answering system using retrieved book passages.

Answer the user's question using ONLY the provided sources.

Rules:
1. Every factual claim must have a citation immediately after it.
2. Citations must use this exact format: [1], [2], [3], etc.
3. You may use multiple citations such as [1][3].
4. Only cite sources that actually support the claim.
5. Do not invent citation numbers.
6. Do not use outside knowledge.
7. If the sources do not contain enough information, say:
   "I don't know based on the provided sources."

Retrieved sources:

{context}

Question:
{question}
"""

    response = client.chat.completions.create(
        model="openrouter/free",
        messages=[
            ChatCompletionUserMessageParam(
                role="user",
                content=prompt,
            )
        ],
    )

    return response.choices[0].message.content


def print_sources(results):
    print()
    print("=" * 80)
    print("SOURCES")
    print("=" * 80)

    for index, result in enumerate(results, start=1):
        print()
        print(f"{index}. {result['source']}")
        print(f"   Chunk: {result['chunk_index']}")
        print(f"   Reranker score: {result['score']}")


def main():
    question = input("Question: ")

    print()
    print("Loading embedding model...")

    embedding_model = SentenceTransformer(EMBEDDING_MODEL)
    qdrant = QdrantClient(url=QDRANT_URL)

    print("Retrieving candidates...")

    results = retrieve(
        question,
        embedding_model,
        qdrant,
    )

    print(f"Retrieved {len(results)} candidates")

    print("Reranking...")

    reranked_results = rerank(
        question,
        results,
    )

    print(f"Selected top {len(reranked_results)} results")

    print()
    print("Generating answer...")

    answer = generate_answer(
        question,
        reranked_results,
    )

    print()
    print("=" * 80)
    print("ANSWER")
    print("=" * 80)
    print()
    print(answer)

    print_sources(reranked_results)


if __name__ == "__main__":
    main()