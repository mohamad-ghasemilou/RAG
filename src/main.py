from rag_pipeline import RAGPipeline


MODEL = "openrouter/free"


def main():
    question = input("Question: ").strip()

    if not question:
        print("Please enter a question.")
        return

    print()
    print("Loading RAG pipeline...")

    rag = RAGPipeline()

    print("Retrieving documents and generating answer...")

    sources = []

    print()
    print("=" * 80)
    print("ANSWER")
    print("=" * 80)
    print()

    for event in rag.ask_stream(question):
        if event["type"] == "sources":
            sources = event["sources"]

        elif event["type"] == "token":
            print(event["content"], end="", flush=True)

    print()
    print()
    print("=" * 80)
    print("SOURCES")
    print("=" * 80)

    for index, source in enumerate(sources, start=1):
        print()
        print(f"{index}. {source['source']}")
        print(f"   Chunk: {source['chunk_index']}")

        if source["score"] is not None:
            print(f"   Similarity score: {source['score']:.4f}")


if __name__ == "__main__":
    main()