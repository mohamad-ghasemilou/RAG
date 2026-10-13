import os

import httpx
from dotenv import load_dotenv

load_dotenv()

api_key = os.environ["OPENROUTER_API_KEY"]

response = httpx.post(
    "https://openrouter.ai/api/v1/chat/completions",
    headers={
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    },
    json={
        "model": "openrouter/free",
        "messages": [
            {
                "role": "user",
                "content": "Explain book retrieval in RAG in one sentence.",
            }
        ],
    },
    timeout=60,
)

response.raise_for_status()

data = response.json()
print(data["choices"][0]["message"]["content"])