from retrieval.query_parser import QueryParser


questions = [
    "Who is Captain Ahab?",
    "What does Captain Ahab want?",
    "Why does Ahab chase Moby Dick?",
]

for question in questions:
    result = QueryParser.parse(question)

    print()
    print("Original:", result["original_query"])
    print("Query:", result["query"])
    print("Keywords:", result["keywords"])