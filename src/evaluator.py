
import csv
import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from trulens.providers.litellm import LiteLLM
from trulens.providers.litellm import provider as litellm_provider

from logger import logger
from rag_pipeline import RAGPipeline


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

RESULTS_FILE = PROJECT_ROOT / "data" / "evaluation_results.csv"

OLLAMA_BASE_URL = "http://localhost:11434"

EVALUATION_MODEL = os.getenv(
    "TRULENS_EVAL_MODEL",
    "ollama/qwen3.5:0.8b-mlx",
)

RAG_CONFIG = os.getenv(
    "RAG_CONFIG",
    "sentence_window_qdrant",
)

VALID_CONFIGS = {
    "sentence_window_qdrant",
    "auto_merging_qdrant",
    "graph_neo4j",
    "hybrid_qdrant_neo4j",
}

TOP_K = os.getenv("TOP_K", "3")

# Replace these examples with questions and reference answers
# verified against your source corpus.
TEST_CASES = [
    {
        "question": "name a Captain",
        "reference_answer": "Captain Scoresby.",
    },
]

FIELDNAMES = [
    "run_id",
    "timestamp",
    "config_name",
    "database",
    "retrieval_strategy",
    "question",
    "reference_answer",
    "answer",
    "source_files",
    "source_count",
    "retrieved_context",
    "retrieval_scores",
    "context_relevance",
    "context_relevance_reason",
    "groundedness",
    "groundedness_reason",
    "faithfulness",
    "faithfulness_reason",
    "factual_correctness",
    "factual_correctness_reason",
    "answer_relevance",
    "answer_relevance_reason",
    "generation_latency_ms",
    "evaluation_latency_ms",
    "total_latency_ms",
    "llm_model",
    "embedding_model",
    "top_k",
    "corpus_version",
    "prompt_version",
    "empty_answer",
    "empty_context",
    "evaluation_status",
    "error",
]


# Compatibility workaround for local Ollama evaluation.
_original_completion = litellm_provider.completion


def _ollama_completion(*args, **kwargs):
    kwargs.setdefault("think", False)
    kwargs.pop("response_format", None)
    return _original_completion(*args, **kwargs)


litellm_provider.completion = _ollama_completion


def generate_answer(rag, question):
    answer_parts = []
    sources = []

    for event in rag.ask_stream(question):
        if event.get("type") == "token":
            answer_parts.append(event.get("content", ""))

        elif event.get("type") == "sources":
            sources = event.get("sources", [])

    return "".join(answer_parts).strip(), sources


def safe_json(value):
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            default=str,
        )
    except Exception:
        return str(value)


def evaluate_metric(metric, *args):
    result = metric(*args)

    if isinstance(result, tuple):
        score = result[0]
        reason = result[1] if len(result) > 1 else ""
    else:
        score = result
        reason = ""

    if score is None:
        raise ValueError("Evaluator returned no score")

    return float(score), str(reason)


def build_factual_correctness(provider):
    def factual_correctness(question, reference_answer, answer):
        system_prompt = (
            "You are a factual correctness evaluator. "
            "Compare the ANSWER against the REFERENCE ANSWER. "
            "Judge whether the answer provides the correct factual "
            "information required by the QUESTION. "
            "Accept semantically equivalent answers. "
            "Do not reward unsupported extra claims. "
            "Use a score from 0 to 3: "
            "0 = incorrect, "
            "1 = mostly incorrect, "
            "2 = mostly correct, "
            "3 = fully correct. "
            "Return the score and a concise explanation."
        )

        user_prompt = (
            f"QUESTION:\n{question}\n\n"
            f"REFERENCE ANSWER:\n{reference_answer}\n\n"
            f"GENERATED ANSWER:\n{answer}"
        )

        return provider.generate_score_and_reasons(
            system_prompt,
            user_prompt,
            min_score_val=0,
            max_score_val=3,
        )

    return factual_correctness


def get_config_metadata(config_name):
    metadata = {
        "sentence_window_qdrant": {
            "database": "Qdrant",
            "retrieval_strategy": "sentence-window",
        },
        "auto_merging_qdrant": {
            "database": "Qdrant",
            "retrieval_strategy": "auto-merging",
        },
        "graph_neo4j": {
            "database": "Neo4j",
            "retrieval_strategy": "graph",
        },
        "hybrid_qdrant_neo4j": {
            "database": "Qdrant + Neo4j",
            "retrieval_strategy": "hybrid",
        },
    }

    return metadata[config_name]


def append_result(row):
    RESULTS_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    file_exists = (
        RESULTS_FILE.exists()
        and RESULTS_FILE.stat().st_size > 0
    )

    with RESULTS_FILE.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=FIELDNAMES,
            extrasaction="ignore",
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)
        file.flush()


def main():
    if not TEST_CASES:
        raise ValueError("TEST_CASES must not be empty")

    if RAG_CONFIG not in VALID_CONFIGS:
        raise ValueError(
            f"Invalid RAG_CONFIG: {RAG_CONFIG}. "
            f"Expected one of: {sorted(VALID_CONFIGS)}"
        )

    model_engine = EVALUATION_MODEL
    if not model_engine.startswith("ollama/"):
        model_engine = f"ollama/{model_engine}"

    provider = LiteLLM(
        model_engine=model_engine,
        api_base=OLLAMA_BASE_URL,
    )

    metrics = {
        "context_relevance": provider.context_relevance,
        "groundedness": (
            provider.groundedness_measure_with_cot_reasons
        ),
        "faithfulness": build_faithfulness(provider),
        "factual_correctness": build_factual_correctness(
            provider
        ),
        "answer_relevance": provider.relevance,
    }

    # The pipeline must actually use RAG_CONFIG.
    # Adapt this constructor if rag_pipeline.py uses a different API.
    rag = RAGPipeline()

    config_metadata = get_config_metadata(RAG_CONFIG)
    run_id = str(uuid.uuid4())

    try:
        for number, case in enumerate(TEST_CASES, start=1):
            question = case["question"]
            reference_answer = case.get("reference_answer", "")

            row = {
                field: ""
                for field in FIELDNAMES
            }

            row.update({
                "run_id": run_id,
                "timestamp": datetime.now(
                    timezone.utc
                ).isoformat(),
                "config_name": RAG_CONFIG,
                "database": config_metadata["database"],
                "retrieval_strategy": (
                    config_metadata["retrieval_strategy"]
                ),
                "question": question,
                "reference_answer": reference_answer,
                "llm_model": EVALUATION_MODEL,
                "embedding_model": os.getenv(
                    "EMBEDDING_MODEL",
                    "BAAI/bge-small-en-v1.5",
                ),
                "top_k": TOP_K,
                "corpus_version": os.getenv(
                    "CORPUS_VERSION",
                    "unspecified",
                ),
                "prompt_version": os.getenv(
                    "PROMPT_VERSION",
                    "unspecified",
                ),
                "empty_answer": False,
                "empty_context": False,
                "evaluation_status": "running",
            })

            case_started = time.perf_counter()

            logger.info(
                "Evaluation started | case=%d/%d | config=%s "
                "| question=%s",
                number,
                len(TEST_CASES),
                RAG_CONFIG,
                question,
            )

            try:
                generation_started = time.perf_counter()

                answer, sources = generate_answer(
                    rag,
                    question,
                )

                generation_ms = (
                    time.perf_counter() - generation_started
                ) * 1000

                row["answer"] = answer
                row["generation_latency_ms"] = round(
                    generation_ms,
                    2,
                )
                row["empty_answer"] = not bool(answer)

                source_texts = [
                    str(source["text"])
                    for source in sources
                    if source.get("text")
                ]

                context = "\n\n".join(source_texts)

                row["retrieved_context"] = context
                row["source_count"] = len(source_texts)

                row["source_files"] = "; ".join(
                    sorted({
                        str(source.get("source", "unknown"))
                        for source in sources
                    })
                )

                row["retrieval_scores"] = safe_json([
                    source.get("score")
                    for source in sources
                ])

                row["empty_context"] = not bool(context.strip())

                if not answer:
                    raise ValueError("RAG returned an empty answer")

                if not context.strip():
                    raise ValueError(
                        "RAG returned no source context"
                    )

                evaluation_started = time.perf_counter()
                evaluation_errors = []

                metric_inputs = {
                    "context_relevance": (
                        question,
                        context,
                    ),
                    "groundedness": (
                        context,
                        answer,
                    ),
                    "faithfulness": (
                        context,
                        answer,
                    ),
                    "factual_correctness": (
                        question,
                        reference_answer,
                        answer,
                    ),
                    "answer_relevance": (
                        question,
                        answer,
                    ),
                }

                for metric_name, metric in metrics.items():
                    if (
                        metric_name == "factual_correctness"
                        and not reference_answer.strip()
                    ):
                        row[metric_name] = ""
                        row[
                            f"{metric_name}_reason"
                        ] = "Skipped: no reference answer"
                        continue

                    try:
                        score, reason = evaluate_metric(
                            metric,
                            *metric_inputs[metric_name],
                        )

                        row[metric_name] = score
                        row[f"{metric_name}_reason"] = reason

                    except Exception as exc:
                        logger.exception(
                            "Metric failed | metric=%s | question=%s",
                            metric_name,
                            question,
                        )

                        evaluation_errors.append(
                            f"{metric_name}: {exc}"
                        )

                        row[f"{metric_name}_reason"] = (
                            f"EVALUATION ERROR: {exc}"
                        )

                row["evaluation_latency_ms"] = round(
                    (
                        time.perf_counter()
                        - evaluation_started
                    ) * 1000,
                    2,
                )

                if evaluation_errors:
                    row["error"] = "; ".join(
                        evaluation_errors
                    )
                    row["evaluation_status"] = (
                        "partial_failure"
                    )
                else:
                    row["evaluation_status"] = "success"

            except Exception as exc:
                logger.exception(
                    "Evaluation case failed | question=%s",
                    question,
                )

                row["error"] = str(exc)

                if row["evaluation_status"] == "running":
                    row["evaluation_status"] = "failed"

            finally:
                row["total_latency_ms"] = round(
                    (
                        time.perf_counter()
                        - case_started
                    ) * 1000,
                    2,
                )

                append_result(row)

                logger.info(
                    "Evaluation recorded | config=%s "
                    "| status=%s | file=%s",
                    RAG_CONFIG,
                    row["evaluation_status"],
                    RESULTS_FILE,
                )

    finally:
        if hasattr(rag, "langfuse"):
            rag.langfuse.flush()

    print(f"Results appended to: {RESULTS_FILE}")
    print(f"Run ID: {run_id}")
    print(f"Configuration: {RAG_CONFIG}")


def build_faithfulness(provider):
    def faithfulness(context, answer):
        system_prompt = (
            "You are a faithfulness evaluator. "
            "Determine whether the claims in the ANSWER are "
            "supported by the SOURCE. Do not use outside knowledge. "
            "Score 0 if no claims are supported, "
            "1 if few are supported, "
            "2 if most are supported, "
            "3 if all claims are supported. "
            "An abstention without unsupported claims scores 3. "
            "Return a score and concise rationale."
        )

        user_prompt = (
            f"SOURCE:\n{context}\n\n"
            f"ANSWER:\n{answer}"
        )

        return provider.generate_score_and_reasons(
            system_prompt,
            user_prompt,
            min_score_val=0,
            max_score_val=3,
        )

    return faithfulness


if __name__ == "__main__":
    main()
