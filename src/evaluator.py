
import asyncio
import os
from pathlib import Path
from trulens_eval import Tru

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCUMENTS_DIR = PROJECT_ROOT / "data" / "documents"

load_dotenv()

# api_key = os.getenv("LLAMA_SECRET_KEY")



# if not api_key:
#     raise ValueError("LLAMA_SECRET_KEY is missing from .env")

# client = AsyncLlamaCloud(api_key=api_key)


async def main():
    files = sorted(DOCUMENTS_DIR.glob("*.txt"))
    tru = Tru()
    tru.reset_database()


if __name__ == "__main__":
    asyncio.run(main())
