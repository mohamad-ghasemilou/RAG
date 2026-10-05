import csv
from pathlib import Path


CSV_PATH = Path("data/faq_qa_pairs.csv")


def load_faqs() -> list[dict]:
    with CSV_PATH.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        return [
            {
                "category": row["category"],
                "question": row["question"],
                "answer": row["answer"],
            }
            for row in reader
        ]