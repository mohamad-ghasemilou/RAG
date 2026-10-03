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

    result = rag.ask(question)

    print()
    print("=" * 80)
    print("ANSWER")
    print("=" * 80)
    print()
    print(result["answer"])

    print()
    print("=" * 80)
    print("SOURCES")
    print("=" * 80)

    for index, source in enumerate(
        result["sources"],
        start=1,
    ):
        print()
        print(f"{index}. {source['source']}")
        print(f"   Chunk: {source['chunk_index']}")
        print(
            f"   Reranker score: "
            f"{source['reranker_score']}"
        )


if __name__ == "__main__":
    main()