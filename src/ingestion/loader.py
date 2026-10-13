from pathlib import Path


DATA_DIR = Path("data/documents")


def load_documents():
    _documents = []

    for file_path in DATA_DIR.glob("*.txt"):
        text = file_path.read_text(encoding="utf-8")

        _documents.append(
            {
                "text": text,
                "metadata": {
                    "source": file_path.name,
                },
            }
        )

    return _documents


if __name__ == "__main__":
    documents = load_documents()

    print(f"Loaded {len(documents)} documents")

    for document in documents[:2]:
        print()
        print("SOURCE:", document["metadata"]["source"])
        print("CHARACTERS:", len(document["text"]))
        print(document["text"][:200])
