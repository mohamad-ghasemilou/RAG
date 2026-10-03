import re


class QueryParser:
    @staticmethod
    def parse(question):
        words = re.findall(r"\b[\w'-]+\b", question.lower())

        stop_words = {
            "a",
            "an",
            "and",
            "are",
            "as",
            "at",
            "be",
            "by",
            "did",
            "do",
            "does",
            "for",
            "from",
            "how",
            "in",
            "is",
            "it",
            "of",
            "on",
            "the",
            "to",
            "was",
            "what",
            "when",
            "where",
            "who",
            "why",
            "with",
        }

        keywords = [
            word
            for word in words
            if word not in stop_words
        ]

        return {
            "original_query": question,
            "query": " ".join(keywords),
            "keywords": keywords,
        }