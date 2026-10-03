import os
from dotenv import load_dotenv
import requests
from openai import OpenAI
from openai.types.chat import ChatCompletionUserMessageParam
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

from bm25_retriever import BM25Retriever
from hybrid_retriever import HybridRetriever

load_dotenv()

QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "books"

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

RERANKER_URL = "http://localhost:5000/rerank"

LLM_BASE_URL = "https://openrouter.ai/api/v1"

TOP_RETRIEVAL = 20
TOP_RERANKED = 5


class RAGPipeline:
    def __init__(self, llm_model):
        self.llm_model = llm_model

        self.embedding_model = SentenceTransformer(
            EMBEDDING_MODEL
        )

        self.qdrant = QdrantClient(
            url=QDRANT_URL
        )

        self.bm25 = BM25Retriever()

        self.hybrid = HybridRetriever(
            self.bm25
        )

        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=os.environ["OPENROUTER_API_KEY"],
        )

    def semantic_search(self, question):
        query_vector = self.embedding_model.encode(
            question,
            normalize_embeddings=True,
        ).tolist()

        search_result = self.qdrant.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,  # type: ignore[arg-type]
            limit=TOP_RETRIEVAL,
            with_payload=True,
        )

        results = []

        for point in search_result.points:
            results.append(
                {
                    "text": point.payload["text"],
                    "source": point.payload["source"],
                    "chunk_index": point.payload["chunk_index"],
                }
            )

        return results

    def hybrid_search(self, question):
        semantic_results = self.semantic_search(
            question
        )

        return self.hybrid.search(
            question,
            semantic_results,
            top_k=TOP_RETRIEVAL,
        )

    def rerank(self, question, results):
        documents = [
            result["text"]
            for result in results
        ]

        response = requests.post(
            RERANKER_URL,
            json={
                "query": question,
                "documents": documents,
            },
            timeout=120,
        )

        response.raise_for_status()

        reranked = response.json()["scores"]

        final_results = []

        for item in reranked[:TOP_RERANKED]:
            document = item["document"]
            score = item["score"]

            for result in results:
                if result["text"] == document:
                    final_results.append(
                        {
                            **result,
                            "reranker_score": score,
                        }
                    )
                    break

        return final_results

    def build_context(self, results):
        context_parts = []

        for index, result in enumerate(
            results,
            start=1,
        ):
            context_parts.append(
                f"[{index}] "
                f"Source: {result['source']}, "
                f"Chunk: {result['chunk_index']}\n"
                f"{result['text']}"
            )

        return "\n\n".join(context_parts)

    def generate_answer(self, question, results):
        context = self.build_context(results)

        prompt = f"""
Use the following context to answer the question.

Only use information supported by the context.

Cite sources using [1], [2], etc.

CONTEXT:

{context}

QUESTION:

{question}

Answer the question clearly and concisely.
"""

        messages = [
            ChatCompletionUserMessageParam(
                role="user",
                content=prompt,
            )
        ]

        response = self.client.chat.completions.create(
            model=self.llm_model,
            messages=messages,
        )

        answer = response.choices[0].message.content

        if not answer:
            raise ValueError(
                "LLM returned an empty answer."
            )

        return answer

    def ask(self, question):
        hybrid_results = self.hybrid_search(
            question
        )

        reranked_results = self.rerank(
            question,
            hybrid_results,
        )

        answer = self.generate_answer(
            question,
            reranked_results,
        )

        return {
            "question": question,
            "answer": answer,
            "sources": reranked_results,
            "context": self.build_context(
                reranked_results
            ),
        }