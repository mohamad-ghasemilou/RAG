import csv
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from trulens.feedback import GroundTruthAgreement
from trulens.providers.openai import OpenAI as TruLensOpenAI

from rag_pipeline import RAGPipeline
from logger import logger

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = PROJECT_ROOT / "data" / "evaluation_results.csv"

# Replace these examples with questions and verified answers
#
# based on your actual documents.

TEST_CASES = [
    {
        "query": "Who is Captain Ahab?",
        "expected_response": (
            "Captain Ahab is the captain of the Pequod "
            "in Herman Melville's Moby-Dick."
        ),
    },
    {
        "query": "What is the Pequod?",
        "expected_response": (
            "The Pequod is the whaling ship commanded by Captain Ahab."
        ),
    },
]

EVALUATION_MODEL = os.getenv(
    "TRULENS_EVAL_MODEL",
    "openrouter/free",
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


def main():
    if not os.getenv("OPENROUTER_API_KEY"):
        raise ValueError("OPENROUTER_API_KEY is missing from .env")

    if not TEST_CASES:
        raise ValueError("TEST_CASES must not be empty")

    # TruLens uses an LLM judge to compare generated answers
    # against the verified expected answers.
    evaluator_provider = TruLensOpenAI(
        model_engine=EVALUATION_MODEL,
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url="https://openrouter.ai/api/v1",
    )

    ground_truth_evaluator = GroundTruthAgreement(
        TEST_CASES,
        provider=evaluator_provider,
    )

    # Build the RAG index once for the entire evaluation run.
    rag = RAGPipeline()
    results = []

    try:
        for number, test_case in enumerate(TEST_CASES, start=1):
            question = test_case["query"]
            expected = test_case["expected_response"]

            logger.info(
                "Evaluation started | case=%d/%d | question=%s",
                number,
                len(TEST_CASES),
                question,
            )

            started_at = time.perf_counter()

            try:
                answer, sources = generate_answer(rag, question)

                if not answer.strip():
                    raise ValueError("RAG returned an empty answer")

                # Evaluate semantic agreement with the expected answer.
                evaluation = ground_truth_evaluator.agreement_measure(
                    prompt=question,
                    response=answer,
                )

                if isinstance(evaluation, tuple):
                    score = evaluation[0]
                    reason = (
                        evaluation[1]
                        if len(evaluation) > 1
                        else ""
                    )
                else:
                    score = evaluation
                    reason = ""

                elapsed_ms = (
                                     time.perf_counter() - started_at
                             ) * 1000

                result = {
                    "question": question,
                    "expected_answer": expected,
                    "actual_answer": answer,
                    "agreement_score": score,
                    "evaluation_reason": reason,
                    "source_files": "; ".join(
                        sorted({
                            str(source["source"])
                            for source in sources
                        })
                    ),
                    "latency_ms": round(elapsed_ms, 2),
                    "error": "",
                }

                logger.info(
                    "Evaluation finished | case=%d | score=%s | latency=%.2fms",
                    number,
                    score,
                    elapsed_ms,
                )

            except Exception as exc:
                logger.exception(
                    "Evaluation failed | case=%d",
                    number,
                )

                result = {
                    "question": question,
                    "expected_answer": expected,
                    "actual_answer": "",
                    "agreement_score": "",
                    "evaluation_reason": "",
                    "source_files": "",
                    "latency_ms": "",
                    "error": str(exc),
                }

            results.append(result)

    finally:
        # The RAG pipeline owns this Langfuse client.
        rag.langfuse.flush()

    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)

    with RESULTS_FILE.open(
            "w",
            newline="",
            encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys()),
        )
        writer.writeheader()
        writer.writerows(results)

    successful = [
        row for row in results if not row["error"]
    ]

    print(f"\nEvaluation completed: {len(successful)}/{len(results)}")
    print(f"Results saved to: {RESULTS_FILE}")

    if successful:
        scores = [
            float(row["agreement_score"])
            for row in successful
            if row["agreement_score"] != ""
        ]

        if scores:
            print(f"Mean agreement score: {sum(scores) / len(scores):.3f}")

if __name__ == "__main__":
    main()
