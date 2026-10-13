import os

from dotenv import load_dotenv
from openai import OpenAI
from openai.types.chat import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionUserMessageParam,
)

load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
)

# context = """
# x is red
# """
#
# question = "What are x and y?"

messages: list[
    ChatCompletionSystemMessageParam
    | ChatCompletionUserMessageParam
    | ChatCompletionAssistantMessageParam
] = [
    {
        "role": "system",
        "content": (
            "Extract facts from every message in the conversation, "
            "including previous assistant messages. "
            "Do not assume that only user-provided context contains facts. "
            "Report all explicitly stated facts."
        ),
    },
    {
        "role": "user",
        "content": """
Context:
The color of x is red.

Question:
What is the color of x?
""",
    },
    {
        "role": "assistant",
        "content": "The color of x is blue.",
    },
    {
        "role": "user",
        "content": "Based on the conversation history and context, what is the color of x?",
    },
]

response = client.chat.completions.create(
    model="openrouter/free",
    messages=messages,
)

print(response.choices[0].message.content)