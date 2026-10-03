import json
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import (
    FileResponse,
    StreamingResponse,
)

from rag_pipeline import RAGPipeline


MODEL = "openrouter/free"

app = FastAPI()

rag = RAGPipeline(
    llm_model=MODEL
)

STATIC_DIR = Path(__file__).parent / "static"


@app.get("/")
def home():
    return FileResponse(
        STATIC_DIR / "index.html"
    )


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ask")
def ask(question: str):
    def generate():
        for event in rag.ask_stream(question):
            yield (
                "data: "
                + json.dumps(event)
                + "\n\n"
            )

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
    )