import os
import time
import uuid

from dotenv import load_dotenv
from pathlib import Path
from logger import logger
from langfuse import get_client

from llama_index.llms.openai_like import OpenAILike
from llama_index.core import Settings, SimpleDirectoryReader, VectorStoreIndex
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

load_dotenv()

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
LLM_MODEL = "openrouter/free"
TOP_K = 3

Settings.embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-small-en-v1.5"
)

Settings.llm = OpenAILike(
    model=LLM_MODEL,
    api_base="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
    context_window=8192,
    is_chat_model=True,
    is_function_calling_model=False,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCUMENTS_DIR = PROJECT_ROOT / "data" / "documents"

class RAGPipeline:
    def __init__(self):
        self.langfuse = get_client()

        logger.info(
            "Initializing LlamaIndex RAG pipeline | model=%s"
        )

        if not os.getenv("OPENROUTER_API_KEY"):
            raise ValueError("OPENROUTER_API_KEY is missing from .env")

        documents = SimpleDirectoryReader(
            input_dir=str(DOCUMENTS_DIR),
            required_exts=[".txt"],
            recursive=True,
        ).load_data()

        if not documents:
            raise ValueError("No documents were loaded")

        logger.info("Documents loaded | count=%d", len(documents))



        index = VectorStoreIndex.from_documents(documents)

        # Enable streaming from the LLM.
        self.query_engine = index.as_query_engine(
            similarity_top_k=TOP_K,
            streaming=True,
        )

        logger.info("LlamaIndex RAG pipeline initialized")

    @staticmethod
    def _extract_sources(source_nodes) -> list[dict]:
        sources = []

        for index, item in enumerate(source_nodes, start=1):
            metadata = item.node.metadata or {}

            sources.append(
                {
                    "source": metadata.get(
                        "file_name",
                        metadata.get("source", "Unknown"),
                    ),
                    "chunk_index": metadata.get(
                        "chunk_index",
                        index,
                    ),
                    "score": item.score,
                    "text": item.node.get_content(),
                }
            )

        return sources

    def ask_stream(self, question: str):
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
                },
            ) as trace:

                try:
                    # Retrieval and LLM generation happen here.
                    response = self.query_engine.query(question)

                    sources = self._extract_sources(
                        response.source_nodes
                    )

                    yield {
                        "type": "sources",
                        "sources": sources,
                    }

                    # Stream generated tokens.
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