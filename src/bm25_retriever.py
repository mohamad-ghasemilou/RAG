import numpy as np
from rank_bm25 import BM25Okapi


class BM25Retriever:
    def __init__(self, metadata_path="data/embeddings/metadata.npy"):
        self.metadata = np.load(
            metadata_path,
            allow_pickle=True,
        )

        self.documents = [
            chunk["text"]
            for chunk in self.metadata
        ]

        tokenized_documents = [
            self.tokenize(document)
            for document in self.documents
        ]

        self.bm25 = BM25Okapi(tokenized_documents)

    @staticmethod
    def tokenize(text):
        return text.lower().split()

    def search(self, query, top_k=20):
        tokenized_query = self.tokenize(query)

        scores = self.bm25.get_scores(tokenized_query)

        ranked_indexes = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True,
        )[:top_k]

        results = []

        for index in ranked_indexes:
            chunk = self.metadata[index]

            results.append(
                {
                    "text": chunk["text"],
                    "source": chunk["metadata"]["source"],
                    "chunk_index": chunk["metadata"]["chunk_index"],
                    "bm25_score": float(scores[index]),
                }
            )

        return results