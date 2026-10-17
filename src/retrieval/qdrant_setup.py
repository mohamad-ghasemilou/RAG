from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "books"
VECTOR_SIZE = 384


def main():
    client = QdrantClient(url=QDRANT_URL)


    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=VECTOR_SIZE,
            distance=Distance.COSINE,
        ),
    )

    print(f"Created collection: {COLLECTION_NAME}")

    collections = client.get_collections()

    print("Collections:")
    for collection in collections.collections:
        print(f"- {collection.name}")


if __name__ == "__main__":
    main()
