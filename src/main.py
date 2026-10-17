from rag_pipeline import RAGPipeline

def main():
    question = input("Question: ").strip()

    if not question:
        print("Please enter a question.")
        return

    print("Loading RAG pipeline...")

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

    print("Finished")

if __name__ == "__main__":
    main()