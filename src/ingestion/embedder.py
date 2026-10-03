from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from ingestion.chunker import chunk_document
from ingestion.loader import load_documents

MODEL_NAME = "BAAI/bge-small-en-v1.5"
OUTPUT_DIR = Path("data/embeddings")


def main():
    print("Loading documents...")

    documents = load_documents()

    chunks = []

    for document in documents:
        document_chunks = chunk_document(document["text"])

        for index, chunk in enumerate(document_chunks):
            chunks.append(
                {
                    "text": chunk,
                    "metadata": {
                        "source": document["metadata"]["source"],
                        "chunk_index": index,
                    },
                }
            )

    print(f"Documents: {len(documents)}")
    print(f"Chunks: {len(chunks)}")

    print()
    print(f"Loading embedding model: {MODEL_NAME}")

    model = SentenceTransformer(MODEL_NAME)

    print("Creating embeddings...")

    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    print()
    print("Embedding complete")
    print(f"Number of vectors: {len(embeddings)}")
    print(f"Vector dimensions: {embeddings.shape[1]}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    np.save(OUTPUT_DIR / "vectors.npy", embeddings)

    np.save(
        OUTPUT_DIR / "metadata.npy",
        np.array(chunks, dtype=object),
        allow_pickle=True,
    )

    print()
    print(f"Saved vectors to: {OUTPUT_DIR / 'vectors.npy'}")
    print(f"Saved metadata to: {OUTPUT_DIR / 'metadata.npy'}")


if __name__ == "__main__":
    main()
