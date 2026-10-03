from pathlib import Path

from datasets import load_dataset


DATA_DIR = Path("data/documents")
NUM_DOCUMENTS = 5_000


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("Downloading dataset...")

    dataset = load_dataset(
        "wikimedia/wikipedia",
        "20231101.en",
        split=f"train[:{NUM_DOCUMENTS}]",
    )

    print(f"Downloaded {len(dataset)} documents.")

    for index, document in enumerate(dataset):
        text = document["text"].strip()

        if not text:
            continue

        file_path = DATA_DIR / f"{index:06d}.txt"

        file_path.write_text(
            text,
            encoding="utf-8",
        )

    print(f"Saved documents to: {DATA_DIR}")


if __name__ == "__main__":
    main()
