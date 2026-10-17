import os
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langfuse import get_client
from llama_index.core import Settings, SimpleDirectoryReader
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.openai_like import OpenAILike

from logger import logger
from utils import (
    build_sentence_window_index,
    get_sentence_window_query_engine,
)

load_dotenv()

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
LLM_MODEL = "openrouter/free"
TOP_K = 3

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCUMENTS_DIR = PROJECT_ROOT / "data" / "documents"
INDEX_DIR = PROJECT_ROOT / "sentence_index"


def configure_models():
    api_key = os.getenv("OPENROUTER_API_KEY")

    if not api_key:
        raise ValueError("OPENROUTER_API_KEY is missing from .env")

    embed_model = HuggingFaceEmbedding(
        model_name=EMBEDDING_MODEL,
    )

    llm = OpenAILike(
        model=LLM_MODEL,
        api_base="https://openrouter.ai/api/v1",
        api_key=api_key,
        context_window=8192,
        is_chat_model=True,
        is_function_calling_model=False,
    )

    Settings.embed_model = embed_model
    Settings.llm = llm

    return embed_model, llm


class RAGPipeline:
    def __init__(self):
        self.langfuse = get_client()
        self.embed_model, self.llm = configure_models()

        logger.info(
            "Initializing sentence-window RAG pipeline | model=%s",
            LLM_MODEL,
        )

        if not DOCUMENTS_DIR.is_dir():
            raise FileNotFoundError(
                f"Documents directory does not exist: {DOCUMENTS_DIR}"
            )

        documents = SimpleDirectoryReader(
            input_dir=str(DOCUMENTS_DIR),
            required_exts=[".txt"],
            recursive=True,
        ).load_data()

        if not documents:
            raise ValueError(
                f"No documents were loaded from {DOCUMENTS_DIR}"
            )

        logger.info("Documents loaded | count=%d", len(documents))

        sentence_index = build_sentence_window_index(
            documents,
            llm=self.llm,
            embed_model=self.embed_model,
            save_dir=str(INDEX_DIR),
        )

        self.query_engine = get_sentence_window_query_engine(sentence_index)

        logger.info("Sentence-window RAG pipeline initialized")

    @staticmethod
    def _extract_sources(source_nodes) -> list[dict]:
        sources = []

        for rank, item in enumerate(source_nodes, start=1):
            metadata = item.node.metadata or {}

            sources.append(
                {
                    "rank": rank,
                    "source": metadata.get(
                        "file_name",
                        metadata.get("source", "Unknown"),
                    ),
                    "chunk_index": metadata.get(
                        "chunk_index",
                        rank,
                    ),
                    "score": item.score,
                    "text": item.node.get_content(),
                }
            )

        return sources

    def ask_stream(self, question: str):
        question = question.strip()

        if not question:
            raise ValueError("Question cannot be empty")

        request_id = str(uuid.uuid4())
        started_at = time.perf_counter()
        answer_parts = []

        logger.info(
            "request_started | id=%s | question=%s",
            request_id,
            question,
        )

        try:
            with self.langfuse.start_as_current_observation(
                as_type="span",
                name="rag-request",
                input={"question": question},
                metadata={
                    "request_id": request_id,
                    "llm_model": LLM_MODEL,
                    "embedding_model": EMBEDDING_MODEL,
                    "top_k": TOP_K,
                    "streaming": True,
                    "retrieval": "sentence-window",
                },
            ) as trace:

                try:
                    response = self.query_engine.query(question)

                    sources = self._extract_sources(
                        response.source_nodes
                    )

                    yield {
                        "type": "sources",
                        "sources": sources,
                    }

                    for token in response.response_gen:
                        if not token:
                            continue

                        answer_parts.append(token)

                        yield {
                            "type": "token",
                            "content": token,
                        }

                    answer = "".join(answer_parts)
                    elapsed_ms = (
                        time.perf_counter() - started_at
                    ) * 1000

                    trace.update(
                        output={
                            "answer": answer,
                            "sources": [
                                {
                                    "source": source["source"],
                                    "chunk_index": source["chunk_index"],
                                    "score": source["score"],
                                }
                                for source in sources
                            ],
                        },
                        metadata={
                            "total_ms": round(elapsed_ms, 2),
                        },
                    )

                    logger.info(
                        "request_finished | id=%s | total=%.2fms",
                        request_id,
                        elapsed_ms,
                    )

                except Exception as exc:
                    trace.update(
                        level="ERROR",
                        status_message=str(exc),
                    )

                    logger.exception(
                        "RAG request failed | id=%s",
                        request_id,
                    )
                    raise

        finally:
            self.langfuse.flush()