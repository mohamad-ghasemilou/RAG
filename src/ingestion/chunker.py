import re

from ingestion.loader import load_documents


CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


def clean_gutenberg_text(text: str) -> str:
    start_marker = "*** START OF THE PROJECT GUTENBERG EBOOK"
    end_marker = "*** END OF THE PROJECT GUTENBERG EBOOK"

    start = text.find(start_marker)

    if start != -1:
        start = text.find("\n", start)
        text = text[start + 1 :]

    end = text.find(end_marker)

    if end != -1:
        text = text[:end]

    return text.strip()


def split_into_paragraphs(text: str) -> list[str]:
    paragraphs = re.split(r"\n\s*\n", text)

    return [
        paragraph.strip()
        for paragraph in paragraphs
        if paragraph.strip()
    ]


def chunk_document(text: str) -> list[str]:
    text = clean_gutenberg_text(text)

    paragraphs = split_into_paragraphs(text)

    chunks = []
    current_paragraphs = []
    current_word_count = 0

    for paragraph in paragraphs:
        paragraph_word_count = len(paragraph.split())

        if (
            current_paragraphs
            and current_word_count + paragraph_word_count > CHUNK_SIZE
        ):
            chunks.append("\n\n".join(current_paragraphs))

            overlap_words = []
            overlap_count = 0

            for previous_paragraph in reversed(current_paragraphs):
                words = previous_paragraph.split()

                if overlap_count + len(words) > CHUNK_OVERLAP:
                    break

                overlap_words.insert(0, previous_paragraph)
                overlap_count += len(words)

            current_paragraphs = overlap_words
            current_word_count = overlap_count

        current_paragraphs.append(paragraph)
        current_word_count += paragraph_word_count

    if current_paragraphs:
        chunks.append("\n\n".join(current_paragraphs))

    return chunks


def main():
    documents = load_documents()

    all_chunks = []

    for document in documents:
        chunks = chunk_document(document["text"])

        for index, chunk in enumerate(chunks):
            all_chunks.append(
                {
                    "text": chunk,
                    "metadata": {
                        "source": document["metadata"]["source"],
                        "chunk_index": index,
                    },
                }
            )

    print(f"Documents: {len(documents)}")
    print(f"Chunks: {len(all_chunks)}")

    for chunk in all_chunks[:3]:
        print()
        print("=" * 80)
        print("SOURCE:", chunk["metadata"]["source"])
        print("CHUNK:", chunk["metadata"]["chunk_index"])
        print("WORDS:", len(chunk["text"].split()))
        print()
        print(chunk["text"][:1000])


if __name__ == "__main__":
    main()
