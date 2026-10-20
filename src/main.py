
import os

from dotenv import load_dotenv


def main():
    load_dotenv()

    config = os.getenv("RAG_CONFIG", "qdrant").strip().lower()

    if config == "graph_neo4j":
        from graph_neo4j_pipeline import RAGPipeline
    elif config == "qdrant":
        from rag_pipeline import RAGPipeline
    else:
        raise ValueError(
            f"Unsupported RAG_CONFIG={config!r}. "
            "Use 'qdrant' or 'graph_neo4j'."
        )

    question = input("Question: ").strip()

    if not question:
        print("Please enter a question.")
        return

    print(f"Loading RAG pipeline ({config})...")
    rag = RAGPipeline()

    print("Retrieving documents and generating answer...")

    sources = []

    print("=" * 80)
    print("ANSWER")
    print("=" * 80)

    for event in rag.ask_stream(question):
        if event["type"] == "sources":
            sources = event["sources"]
        elif event["type"] == "token":
            print(event["content"], end="", flush=True)

    print("\n")

    if sources:
        print("=" * 80)
        print("SOURCES")
        print("=" * 80)

        for source in sources:
            print(
                f"[{source['rank']}] "
                f"{source['source']} "
                f"(score={source.get('score')})"
            )


if __name__ == "__main__":
    main()
