import os

from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient

from ingest import COLLECTION_NAME


load_dotenv()


client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
)

qdrant = QdrantClient(
    host="localhost",
    port=6333,
)


def create_embedding(text: str) -> list[float]:
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text,
    )

    return response.data[0].embedding


def retrieve(question: str, limit: int = 5) -> list[dict]:
    query_vector = create_embedding(question)

    results = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=limit,
    ).points

    return [
        {
            "score": result.score,
            "category": result.payload["category"],
            "question": result.payload["question"],
            "answer": result.payload["answer"],
        }
        for result in results
    ]