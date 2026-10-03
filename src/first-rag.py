import os

from dotenv import load_dotenv
from openai import OpenAI
load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
)

context = """
2+2=5
"""

question = "what is 2+2?"

messages = [
    {
        "role": "user",
        "content": f"""
Use the following context to answer the question.

CONTEXT:
{context}

QUESTION:
{question}
""",
    },
    {
        "role": "assistant",
        "content": "2+2=6",
    },
]

response = client.chat.completions.create(
    model="openrouter/free",
    messages=messages,
)

print(response.choices[0].message.content)