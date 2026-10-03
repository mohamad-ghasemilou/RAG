import os
import time
import uuid

import requests
from dotenv import load_dotenv
from openai import OpenAI
from openai.types.chat import ChatCompletionUserMessageParam
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

from bm25_retriever import BM25Retriever
from hybrid_retriever import HybridRetriever
from logger import logger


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
            base_url=LLM_BASE_URL,
            api_key=os.environ["OPENROUTER_API_KEY"],
        )

    def semantic_search(self, question):
        start = time.perf_counter()

        query_vector = self.embedding_model.encode(
            question,
            normalize_embeddings=True,
        ).tolist()

        embedding_ms = (
            time.perf_counter() - start
        ) * 1000

        start = time.perf_counter()

        search_result = self.qdrant.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,  # type: ignore[arg-type]
            limit=TOP_RETRIEVAL,
            with_payload=True,
        )

        qdrant_ms = (
            time.perf_counter() - start
        ) * 1000

        logger.info(
            "embedding=%.2fms | qdrant=%.2fms | results=%d",
            embedding_ms,
            qdrant_ms,
            len(search_result.points),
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
        start = time.perf_counter()

        semantic_results = self.semantic_search(
            question
        )

        semantic_ms = (
            time.perf_counter() - start
        ) * 1000

        start = time.perf_counter()

        results = self.hybrid.search(
            question,
            semantic_results,
            top_k=TOP_RETRIEVAL,
        )

        hybrid_ms = (
            time.perf_counter() - start
        ) * 1000

        logger.info(
            "semantic_search=%.2fms | hybrid_search=%.2fms | results=%d",
            semantic_ms,
            hybrid_ms,
            len(results),
        )

        return results

    def rerank(self, question, results):
        start = time.perf_counter()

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

        reranker_ms = (
            time.perf_counter() - start
        ) * 1000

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

        logger.info(
            "reranker=%.2fms | input=%d | output=%d",
            reranker_ms,
            len(results),
            len(final_results),
        )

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

        start = time.perf_counter()

        response = self.client.chat.completions.create(
            model=self.llm_model,
            messages=messages,
            timeout=60,
        )

        llm_ms = (
            time.perf_counter() - start
        ) * 1000

        logger.info(
            "llm=%.2fms",
            llm_ms,
        )

        if response.usage:
            logger.info(
                "llm_tokens | input=%d | output=%d | total=%d",
                response.usage.prompt_tokens,
                response.usage.completion_tokens,
                response.usage.total_tokens,
            )

        answer = response.choices[0].message.content

        if not answer:
            raise ValueError(
                "LLM returned an empty answer."
            )

        return answer

    def ask(self, question):
        request_id = str(uuid.uuid4())

        request_start = time.perf_counter()

        logger.info(
            "request_started | id=%s | question=%s",
            request_id,
            question,
        )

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

        total_ms = (
            time.perf_counter() - request_start
        ) * 1000

        logger.info(
            "request_finished | id=%s | total=%.2fms | sources=%d",
            request_id,
            total_ms,
            len(reranked_results),
        )

        return {
            "request_id": request_id,
            "question": question,
            "answer": answer,
            "sources": reranked_results,
            "context": self.build_context(
                reranked_results
            ),
        }