from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct

QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "faq"

EMBEDDINGS_PATH = Path("data/embeddings/vectors.npy")
METADATA_PATH = Path("data/embeddings/metadata.npy")

BATCH_SIZE = 100


def main():
    print("Loading embeddings...")

    vectors = np.load(EMBEDDINGS_PATH)
    metadata = np.load(
        METADATA_PATH,
        allow_pickle=True,
    )

    print(f"Vectors: {len(vectors)}")
    print(f"Metadata: {len(metadata)}")
    print(f"Vector dimensions: {vectors.shape[1]}")

    if len(vectors) != len(metadata):
        raise ValueError("Vectors and metadata have different lengths.")

    client = QdrantClient(url=QDRANT_URL)

    # Create the collection if it doesn't exist
    collections = client.get_collections().collections

    if not any(
        collection.name == COLLECTION_NAME
        for collection in collections
    ):
        from qdrant_client.models import Distance, VectorParams

        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=vectors.shape[1],
                distance=Distance.COSINE,
            ),
        )

    total = len(vectors)

    print()
    print(f"Uploading {total} points to Qdrant...")

    for start in range(0, total, BATCH_SIZE):
        end = min(start + BATCH_SIZE, total)

        points = []

        for index in range(start, end):
            chunk = metadata[index]

            points.append(
                PointStruct(
                    id=index,
                    vector=vectors[index].tolist(),
                    payload=chunk,
                )
            )

        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points,
        )

        print(f"Uploaded {end}/{total}")

    collection = client.get_collection(COLLECTION_NAME)

    print()
    print("Upload complete")
    print(f"Points in Qdrant: {collection.points_count}")


if __name__ == "__main__":
    main()