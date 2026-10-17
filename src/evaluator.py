import os
import csv
import time
from pathlib import Path

from dotenv import load_dotenv
from trulens.providers.litellm import LiteLLM
from trulens.providers.litellm import provider as litellm_provider

from logger import logger
from rag_pipeline import RAGPipeline

_original_litellm_completion = litellm_provider.completion


def _ollama_completion(*args, **kwargs):
    # qwen3.5 thinking models return empty `content` when TruLens asks for
    # structured JSON, so disable thinking and score from plain text.
    kwargs.setdefault("think", False)
    kwargs.pop("response_format", None)
    return _original_litellm_completion(*args, **kwargs)


litellm_provider.completion = _ollama_completion


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = PROJECT_ROOT / "data" / "evaluation_results.csv"

OLLAMA_BASE_URL = "http://localhost:11434"

TEST_CASES = [
    "name a Captain",
]

EVALUATION_MODEL = os.getenv(
    "TRULENS_EVAL_MODEL",
    "ollama/qwen3.5:0.8b-mlx",
)

def generate_answer(rag, question):
    answer_parts = []
    sources = []

    for event in rag.ask_stream(question):
        if event["type"] == "token":
            answer_parts.append(event["content"])
        elif event["type"] == "sources":
            sources = event["sources"]

    return "".join(answer_parts), sources


def evaluate_metric(metric, *args):
    """Return a score and explanation, preserving individual failures."""
    try:
        result = metric(*args)

        if isinstance(result, tuple):
            score = result[0]
            reason = result[1] if len(result) > 1 else ""
        else:
            score = result
            reason = ""

        if score is None:
            raise ValueError("Evaluator returned no score")

        return float(score), str(reason), ""

    except Exception as exc:
        logger.exception("RAG Triad metric failed")
        raise


def main():
    if not TEST_CASES:
        raise ValueError("TEST_CASES must not be empty")

    # All metrics use the local Ollama model.
    model_engine = EVALUATION_MODEL
    if not model_engine.startswith("ollama/"):
        model_engine = f"ollama/{model_engine}"

    provider = LiteLLM(
        model_engine=model_engine,
        api_base=OLLAMA_BASE_URL,
    )

    def faithfulness(context, statement):
        """Score whether answer claims are supported by retrieved context."""
        system_prompt = (
            "You are a FAITHFULNESS grader. Measure whether the ANSWER "
            "is factually consistent with the SOURCE. Identify claims "
            "in the ANSWER and check if each can be inferred from the "
            "SOURCE. Do not use outside knowledge.\n\n"
            "Score 0 if none of the claims are supported.\n"
            "Score 1 if a few claims are supported.\n"
            "Score 2 if most claims are supported.\n"
            "Score 3 if every claim is supported by the SOURCE.\n"
            "Unsupported or contradictory claims must lower the score. "
            "Abstentions with no extra claims score 3.\n\n"
            "Output only a single-line JSON object with exactly these "
            'keys: "criteria" (rationale), "supporting_evidence" '
            '(SOURCE sentences or NOTHING FOUND), "score" (0, 1, 2, or 3).'
        )
        user_prompt = (
            f"SOURCE: {context}\n\n"
            f"ANSWER: {statement}\n\n"
            "FAITHFULNESS:"
        )
        return provider.generate_score_and_reasons(
            system_prompt,
            user_prompt,
            min_score_val=0,
            max_score_val=3,
        )

    metrics = {
        "context_relevance": (
            provider.context_relevance
        ),
        "groundedness": (
            provider.groundedness_measure_with_cot_reasons
        ),
        "faithfulness": faithfulness,
        "answer_relevance": (
            provider.relevance
        ),
    }

    rag = RAGPipeline()
    results = []

    try:
        for number, question in enumerate(
            TEST_CASES, start=1
        ):
            logger.info(
                "Evaluation started | case=%d/%d | question=%s",
                number,
                len(TEST_CASES),
                question,
            )

            started_at = time.perf_counter()

            row = {
                "question": question,
                "answer": "",
                "source_files": "",
                "context_relevance": "",
                "context_relevance_reason": "",
                "groundedness": "",
                "groundedness_reason": "",
                "faithfulness": "",
                "faithfulness_reason": "",
                "answer_relevance": "",
                "answer_relevance_reason": "",
                "generation_latency_ms": "",
                "evaluation_latency_ms": "",
                "error": "",
            }

            try:
                generation_started = time.perf_counter()

                answer, sources = generate_answer(
                    rag, question
                )

                generation_ms = (
                    time.perf_counter() - generation_started
                ) * 1000

                if not answer.strip():
                    raise ValueError(
                        "RAG returned an empty answer"
                    )

                # Evaluate the actual retrieved context, not
                # the whole document collection.
                context = "\n\n".join(
                    source["text"]
                    for source in sources
                    if source.get("text")
                )

                row["answer"] = answer
                row["source_files"] = "; ".join(
                    sorted({
                        str(source["source"])
                        for source in sources
                    })
                )
                row["generation_latency_ms"] = round(
                    generation_ms, 2
                )

                if not context.strip():
                    raise ValueError(
                        "RAG returned no source context"
                    )

                evaluation_started = time.perf_counter()

                # 1. Question vs. retrieved context
                score, reason, error = evaluate_metric(
                    metrics["context_relevance"],
                    question,
                    context,
                )
                row["context_relevance"] = score
                row["context_relevance_reason"] = reason

                # 2. Retrieved context vs. generated answer
                score, reason, error2 = evaluate_metric(
                    metrics["groundedness"],
                    context,
                    answer,
                )
                row["groundedness"] = score
                row["groundedness_reason"] = reason

                # 3. Claims in the answer vs. retrieved context
                score, reason, error3 = evaluate_metric(
                    metrics["faithfulness"],
                    context,
                    answer,
                )
                row["faithfulness"] = score
                row["faithfulness_reason"] = reason

                # 4. Question vs. generated answer
                score, reason, error4 = evaluate_metric(
                    metrics["answer_relevance"],
                    question,
                    answer,
                )
                row["answer_relevance"] = score
                row["answer_relevance_reason"] = reason

                row["evaluation_latency_ms"] = round(
                    (
                        time.perf_counter()
                        - evaluation_started
                    ) * 1000,
                    2,
                )

                errors = [
                    error
                    for error in (error, error2, error3, error4)
                    if error
                ]
                row["error"] = "; ".join(errors)

                logger.info(
                    "Evaluation finished | case=%d "
                    "| context=%s | groundedness=%s "
                    "| faithfulness=%s | answer=%s",
                    number,
                    row["context_relevance"],
                    row["groundedness"],
                    row["faithfulness"],
                    row["answer_relevance"],
                )

            except Exception as exc:
                logger.exception(
                    "Evaluation case failed | case=%d",
                    number,
                )
                row["error"] = str(exc)

            results.append(row)

    finally:
        rag.langfuse.flush()

    RESULTS_FILE.parent.mkdir(
        parents=True, exist_ok=True
    )

    with RESULTS_FILE.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys()),
        )
        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to: {RESULTS_FILE}")
    print(f"Evaluation model: {EVALUATION_MODEL}")

    for metric_name in (
        "context_relevance",
        "groundedness",
        "faithfulness",
        "answer_relevance",
    ):
        scores = [
            float(row[metric_name])
            for row in results
            if row[metric_name] != ""
        ]

        if scores:
            print(
                f"Mean {metric_name}: "
                f"{sum(scores) / len(scores):.3f} "
                f"({len(scores)}/{len(results)} scored)"
            )


if __name__ == "__main__":
    main()
