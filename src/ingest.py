import os

from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance

from load_csv import load_faqs


load_dotenv()

COLLECTION_NAME = "faq"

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


def create_collection(vector_size: int):
    collections = qdrant.get_collections().collections

    if any(collection.name == COLLECTION_NAME for collection in collections):
        qdrant.delete_collection(COLLECTION_NAME)

    qdrant.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=vector_size,
            distance=Distance.COSINE,
        ),
    )


def ingest():
    faqs = load_faqs()

    if not faqs:
        print("No FAQ data found.")
        return

    first_text = f"""
Category: {faqs[0]["category"]}

Question: {faqs[0]["question"]}

Answer: {faqs[0]["answer"]}
""".strip()

    first_embedding = create_embedding(first_text)

    create_collection(len(first_embedding))

    points = []

    for index, faq in enumerate(faqs):
        text = f"""
Category: {faq["category"]}

Question: {faq["question"]}

Answer: {faq["answer"]}
""".strip()

        embedding = create_embedding(text)

        point = PointStruct(
            id=index,
            vector=embedding,
            payload={
                "category": faq["category"],
                "question": faq["question"],
                "answer": faq["answer"],
            },
        )

        points.append(point)

    qdrant.upsert(
        collection_name=COLLECTION_NAME,
        points=points,
    )

    print(f"Ingested {len(points)} FAQs.")


if __name__ == "__main__":
    ingest()