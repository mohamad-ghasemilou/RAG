import os

from openai import OpenAI
from openai.types.chat import (
    ChatCompletionSystemMessageParam,
    ChatCompletionUserMessageParam,
)

from retrieve import retrieve


client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
)


def answer_question(question: str) -> str:
    results = retrieve(question)

    if not results:
        return "اطلاعات کافی برای پاسخ به این سوال پیدا نشد."

    context = "\n\n".join(
        f"""
Category: {result["category"]}

Question: {result["question"]}

Answer: {result["answer"]}
""".strip()
        for result in results
    )

    messages: list[
        ChatCompletionSystemMessageParam
        | ChatCompletionUserMessageParam
    ] = [
        {
            "role": "system",
            "content": """
You are a helpful FAQ assistant.

Answer the user's question using ONLY the provided context.

If the answer cannot be found in the context, say:
"اطلاعات کافی برای پاسخ به این سوال پیدا نشد."

Do not invent information.
""".strip(),
        },
        {
            "role": "user",
            "content": f"""
CONTEXT:

{context}

QUESTION:

{question}
""".strip(),
        },
    ]

    response = client.chat.completions.create(
        model="qwen3:4b",
        messages=messages,
    )

    return response.choices[0].message.content or ""


def main():
    print("FAQ RAG (Ollama + Qwen3:4B)")
    print("Type 'exit' to quit.")

    while True:
        question = input("\nQuestion: ").strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        answer = answer_question(question)

        print("\nAnswer:")
        print(answer)


if __name__ == "__main__":
    main()