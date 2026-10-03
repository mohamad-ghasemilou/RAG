from pathlib import Path
from urllib.request import urlopen


DATA_DIR = Path("data/documents")

BOOKS = {
    "1342": "Pride and Prejudice",
    "2701": "Moby Dick",
    "1661": "The Adventures of Sherlock Holmes",
    "84": "Frankenstein",
    "11": "Alice's Adventures in Wonderland",
    "98": "A Tale of Two Cities",
    "345": "Dracula",
    "74": "The Adventures of Tom Sawyer",
    "76": "Adventures of Huckleberry Finn",
    "5200": "Metamorphosis",
    "16328": "Beowulf",
    "1232": "The Prince",
    "2600": "War and Peace",
    "1184": "The Count of Monte Cristo",
    "4300": "Ulysses",
}


def download_book(book_id: str, title: str):
    url = f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt"

    print(f"Downloading: {title}")

    try:
        with urlopen(url, timeout=30) as response:
            text = response.read().decode("utf-8")

        file_path = DATA_DIR / f"{book_id}.txt"
        file_path.write_text(text, encoding="utf-8")

        print(f"  Saved: {file_path}")
        print(f"  Size: {len(text):,} characters")

    except Exception as error:
        print(f"  Failed: {error}")


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    for book_id, title in BOOKS.items():
        download_book(book_id, title)

    print()
    print(f"Books are stored in: {DATA_DIR}")


if __name__ == "__main__":
    main()
