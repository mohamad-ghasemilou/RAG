from rag_pipeline import RAGPipeline


MODEL = "openrouter/free"


def main():
    question = input("Question: ")

    print()
    print("Loading RAG pipeline...")

    rag = RAGPipeline(
        llm_model=MODEL
    )

    print("Retrieving and reranking...")

    stream = rag.ask_stream(question)

    sources = None

    print()
    print("=" * 80)
    print("ANSWER")
    print("=" * 80)
    print()

    for event in stream:
        if event["type"] == "sources":
            sources = event["sources"]

        elif event["type"] == "token":
            print(
                event["content"],
                end="",
                flush=True,
            )

    print()

    print()
    print("=" * 80)
    print("SOURCES")
    print("=" * 80)

    if sources:
        for index, source in enumerate(
            sources,
            start=1,
        ):
            print()
            print(f"{index}. {source['source']}")
            print(
                f"   Chunk: {source['chunk_index']}"
            )
            print(
                f"   Reranker score: "
                f"{source['reranker_score']}"
            )


if __name__ == "__main__":
    main()