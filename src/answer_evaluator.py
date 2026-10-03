import json
import os

from dotenv import load_dotenv
from openai import OpenAI
from openai.types.chat import ChatCompletionUserMessageParam

load_dotenv()


class AnswerEvaluator:
    def __init__(self):
        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=os.environ["OPENROUTER_API_KEY"],
        )

    def evaluate(
        self,
        question,
        context,
        answer,
        reference_answer,
    ):
        prompt = f"""
You are evaluating a RAG system.

QUESTION:
{question}

REFERENCE ANSWER:
{reference_answer}

RETRIEVED CONTEXT:
{context}

GENERATED ANSWER:
{answer}

Evaluate:

1. Faithfulness:
Are the important claims in the answer supported by the retrieved context?

2. Relevance:
Does the answer directly answer the question?

3. Correctness:
Does the answer agree with the reference answer?

Return ONLY valid JSON:

{{
    "faithfulness": 0.0,
    "relevance": 0.0,
    "correctness": 0.0,
    "explanation": "short explanation"
}}

All scores must be between 0 and 1.
"""

        response = self.client.chat.completions.create(
            model="openrouter/free",
            messages=[
                ChatCompletionUserMessageParam(
                    role="user",
                    content=prompt,
                )
            ],
        )

        content = response.choices[0].message.content

        if not content:
            raise ValueError(
                "Evaluator returned an empty response."
            )

        return json.loads(content)