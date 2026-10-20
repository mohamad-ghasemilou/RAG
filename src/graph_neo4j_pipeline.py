
import os
import re
import time
import uuid

from dotenv import load_dotenv
from langfuse import get_client
from neo4j import GraphDatabase
from llama_index.llms.ollama import Ollama

from logger import logger


load_dotenv()

LLM_MODEL = "qwen3.5:0.8b-mlx"

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were",
    "what", "who", "where", "when", "why", "how",
    "do", "does", "did", "can", "could", "would",
    "please", "tell", "me", "of", "in", "on", "to",
    "for", "and", "or", "with", "about", "name",
}


class RAGPipeline:
    def __init__(self):
        self.langfuse = get_client()

        uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
        username = os.getenv("NEO4J_USERNAME", "neo4j")
        password = os.getenv("NEO4J_PASSWORD")
        database = os.getenv("NEO4J_DATABASE", "neo4j")

        if not password:
            raise ValueError("NEO4J_PASSWORD is missing from .env")

        self.database = database
        self.driver = GraphDatabase.driver(
            uri,
            auth=(username, password),
        )
        self.driver.verify_connectivity()

        self.llm = Ollama(
            model=LLM_MODEL,
            request_timeout=120.0,
            context_window=8192,
            thinking=False,
            streaming=True,
            num_predict=512,
        )

        logger.info(
            "Neo4j RAG pipeline initialized | model=%s | database=%s",
            LLM_MODEL,
            database,
        )

    @staticmethod
    def _extract_sources(records):
        return [
            {
                "rank": rank,
                "source": record["file_name"] or "Unknown",
                "chunk_index": record["chunk_index"],
                "score": record["score"],
                "text": record["text"],
            }
            for rank, record in enumerate(records, start=1)
        ]

    def _retrieve(self, question, limit=5):
        terms = [
            term for term in re.findall(
                r"[a-zA-Z0-9]+", question.lower()
            )
            if term not in STOP_WORDS and len(term) > 1
        ]

        if not terms:
            return []

        cypher = """
        MATCH (c:Chunk)
        WITH c,
             [term IN $terms
              WHERE toLower(coalesce(c.text, ''))
                    CONTAINS term] AS matched_terms
        WHERE size(matched_terms) > 0
        RETURN
            c.text AS text,
            c.file_name AS file_name,
            c.chunk_index AS chunk_index,
            toFloat(size(matched_terms))
                / size($terms) AS score
        ORDER BY score DESC, c.file_name, c.chunk_index
        LIMIT $limit
        """

        with self.driver.session(database=self.database) as session:
            result = session.run(
                cypher,
                terms=terms,
                limit=limit,
            )
            return [record.data() for record in result]

    def ask_stream(self, question):
        question = question.strip()

        if not question:
            raise ValueError("Question cannot be empty.")

        request_id = str(uuid.uuid4())
        started_at = time.perf_counter()

        logger.info(
            "request_started | id=%s | retrieval=graph_neo4j | question=%s",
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
                    "retrieval": "graph_neo4j",
                    "retrieval_method": "cypher_keyword",
                },
            ) as trace:
                try:
                    records = self._retrieve(question)
                    sources = self._extract_sources(records)

                    yield {
                        "type": "sources",
                        "sources": sources,
                    }

                    if not sources:
                        answer = (
                            "I don't know based on the provided sources. "
                            "No matching chunks were found in Neo4j."
                        )
                        yield {
                            "type": "token",
                            "content": answer,
                        }
                    else:
                        context = "\n\n".join(
                            f"[{source['rank']}] "
                            f"File: {source['source']}\n"
                            f"Chunk: {source['chunk_index']}\n"
                            f"{source['text']}"
                            for source in sources
                        )

                        prompt = f"""Answer the question using only
the supplied source excerpts.

Rules:
- Do not invent facts or names.
- If the sources do not support an answer, say so.
- Cite supporting excerpts using their labels, such as [1].

Sources:
{context}

Question: {question}

Answer:"""

                        answer_parts = []

                        for response in self.llm.stream_complete(prompt):
                            token = response.delta or ""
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
                            "retrieved_chunks": len(sources),
                        },
                    )

                    logger.info(
                        "request_finished | id=%s | total=%.2fms | chunks=%d",
                        request_id,
                        elapsed_ms,
                        len(sources),
                    )

                except Exception as exc:
                    trace.update(
                        level="ERROR",
                        status_message=str(exc),
                    )
                    logger.exception(
                        "Neo4j RAG request failed | id=%s",
                        request_id,
                    )
                    raise

        finally:
            self.langfuse.flush()

    def close(self):
        self.driver.close()
