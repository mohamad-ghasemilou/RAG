
import os
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langfuse import get_client
from llama_index.core import Settings, SimpleDirectoryReader
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama

from logger import logger
from utils import (
    build_sentence_window_index,
    get_sentence_window_query_engine,
    build_automerging_index,
    get_automerging_query_engine,
)


load_dotenv()

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
LLM_MODEL = "qwen3.5:0.8b-mlx"

RETRIEVAL_MODE = os.getenv(
    "RAG_RETRIEVAL",
    "auto_merging_full",
).strip().lower()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCUMENTS_DIR = PROJECT_ROOT / "data" / "documents"

SENTENCE_INDEX_DIR = PROJECT_ROOT / "sentence_index"
AUTO_MERGING_INDEX_DIR = PROJECT_ROOT / "auto_merging_index"


def configure_models():
    embed_model = HuggingFaceEmbedding(
        model_name=EMBEDDING_MODEL,
    )

    llm = Ollama(
        model=LLM_MODEL,
        request_timeout=120.0,
        context_window=8192,
        thinking=False,
        streaming=True,
        num_predict=512,
    )

    Settings.embed_model = embed_model
    Settings.llm = llm

    return embed_model, llm


class RAGPipeline:
    def __init__(self):
        if RETRIEVAL_MODE not in {
            "sentence_window",
            "auto_merging",
        }:
            raise ValueError(
                "RAG_RETRIEVAL must be 'sentence_window' "
                "or 'auto_merging'."
            )

        self.langfuse = get_client()
        self.embed_model, self.llm = configure_models()

        logger.info(
            "Initializing RAG pipeline | retrieval=%s | model=%s",
            RETRIEVAL_MODE,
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

        if RETRIEVAL_MODE == "sentence_window":
            index = build_sentence_window_index(
                documents,
                llm=self.llm,
                embed_model=self.embed_model,
                save_dir=str(SENTENCE_INDEX_DIR),
            )

            self.query_engine = get_sentence_window_query_engine(
                index
            )

        else:
            index = build_automerging_index(
                documents,
                llm=self.llm,
                embed_model=self.embed_model,
                save_dir=str(AUTO_MERGING_INDEX_DIR),
                chunk_sizes=[2048, 512, 128],
            )

            self.query_engine = get_automerging_query_engine(
                index,
                similarity_top_k=12,
                merge_threshold=0.5,
            )

        logger.info(
            "RAG pipeline initialized | retrieval=%s",
            RETRIEVAL_MODE,
        )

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
                    "chunk_index": metadata.get("chunk_index", rank),
                    "score": item.score,
                    "text": item.node.get_content(),
                }
            )

        return sources

    def ask_stream(self, question: str):
        question = question.strip()

        if not question:
            raise ValueError("Question cannot be empty.")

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
                    "retrieval": RETRIEVAL_MODE,
                    "streaming": True,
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
