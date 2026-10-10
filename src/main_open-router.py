import os

from dotenv import load_dotenv
from openai import OpenAI
from openai.types.chat import (
    ChatCompletionSystemMessageParam,
    ChatCompletionUserMessageParam,
)

from retrieve import retrieve


load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
)


def answer_question(question: str) -> str:
    results = retrieve(question)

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
You are a helpful assistant.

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
        model="openrouter/free",
        messages=messages,
    )

    return response.choices[0].message.content or ""


def main():
    print("FAQ RAG")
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