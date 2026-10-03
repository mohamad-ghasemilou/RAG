import json

from answer_evaluator import AnswerEvaluator
from rag_pipeline import RAGPipeline


MODEL = "openrouter/free"


def evaluate():
    with open("data/answer_evaluation.json","r") as file:
        dataset = json.load(file)

    rag = RAGPipeline(
        llm_model=MODEL
    )

    evaluator = AnswerEvaluator()

    scores = []

    for item in dataset:
        question = item["question"]
        reference_answer = item["reference_answer"]

        print()
        print("=" * 80)
        print("QUESTION")
        print("=" * 80)
        print(question)

        print()
        print("Generating answer...")

        result = rag.ask(question)

        print()
        print("ANSWER")
        print("=" * 80)
        print(result["answer"])

        print()
        print("EVALUATING ANSWER...")

        evaluation = evaluator.evaluate(
            question=question,
            context=result["context"],
            answer=result["answer"],
            reference_answer=reference_answer,
        )

        scores.append(evaluation)

        print()
        print("EVALUATION")
        print("=" * 80)
        print(
            "Faithfulness:",
            evaluation["faithfulness"],
        )
        print(
            "Relevance:",
            evaluation["relevance"],
        )
        print(
            "Correctness:",
            evaluation["correctness"],
        )
        print(
            "Explanation:",
            evaluation["explanation"],
        )

    count = len(scores)

    print()
    print("=" * 80)
    print("FINAL RESULTS")
    print("=" * 80)

    print(
        f"Faithfulness: "
        f"{sum(x['faithfulness'] for x in scores) / count:.2f}"
    )

    print(
        f"Relevance: "
        f"{sum(x['relevance'] for x in scores) / count:.2f}"
    )

    print(
        f"Correctness: "
        f"{sum(x['correctness'] for x in scores) / count:.2f}"
    )


if __name__ == "__main__":
    evaluate()