import os

from dotenv import load_dotenv
# from llama_index import (
#     Document,
#     VectorStoreIndex,
#     ServiceContext,
#     SimpleDirectoryReader,
# )
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.openrouter import OpenRouter

from ingestion.loader import load_documents

from llama_index.core import Document, VectorStoreIndex

load_dotenv()

if not os.getenv("OPENROUTER_API_KEY"):
    raise ValueError("OPENROUTER_API_KEY is missing from .env")


EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
LLM_MODEL = "openrouter/free"


def main():
    # Load documents from your existing loader.
    documents = SimpleDirectoryReader(
        input_files=[str(path) for path in load_documents()]
    ).load_data()

    if not documents:
        raise ValueError("No documents were loaded")

    # Combine loaded documents into one document.
    document = Document(
        text="\n\n".join(doc.text for doc in documents)
    )

    # Configure the LLM and embedding model.
    service_context = ServiceContext.from_defaults(
        llm=OpenRouter(
            model=LLM_MODEL,
        ),
        embed_model=HuggingFaceEmbedding(
            model_name=EMBEDDING_MODEL,
        ),
    )

    # Build the vector index.
    index = VectorStoreIndex.from_documents(
        [document],
        service_context=service_context,
        show_progress=True,
    )

    # Query the index.
    query_engine = index.as_query_engine(
        similarity_top_k=3,
    )

    question = (
        "What are steps to take when finding projects "
        "to build your experience?"
    )

    response = query_engine.query(question)

    print(str(response))


if __name__ == "__main__":
    main()