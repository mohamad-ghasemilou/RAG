from flask import Flask, jsonify, request
from FlagEmbedding import FlagReranker


MODEL_NAME = "BAAI/bge-reranker-base"

reranker = FlagReranker(
    MODEL_NAME,
    use_fp16=False,
)

app = Flask(__name__)


@app.route("/.well-known/ready", methods=["GET"])
def readiness_check():
    return "Ready", 200


@app.route("/meta", methods=["GET"])
def meta():
    return jsonify(
        {
            "status": "Ready",
            "model": MODEL_NAME,
        }
    ), 200


@app.route("/rerank", methods=["POST"])
def rerank():
    try:
        data = request.get_json()

        if not data:
            return jsonify({"error": "Request body is required"}), 400

        query = data.get("query")
        documents = data.get("documents")

        if not query:
            return jsonify({"error": "Missing 'query'"}), 400

        if not isinstance(documents, list):
            return jsonify({"error": "'documents' must be a list"}), 400

        if not documents:
            return jsonify({"results": []}), 200

        pairs = [(query, document) for document in documents]

        scores = reranker.compute_score(pairs)

        if not isinstance(scores, list):
            scores = scores.tolist()

        results = [
            {
                "document": document,
                "score": float(score),
            }
            for document, score in zip(documents, scores)
        ]

        # Highest relevance first
        results = [
            {
                "document": document,
                "score": float(score),
            }
            for document, score in zip(documents, scores)
        ]

        results.sort(
            key=lambda result: result["score"],
            reverse=True,
        )

        return jsonify({"scores": results}), 200

    except Exception as error:
        return jsonify({"error": str(error)}), 500


def run_app():
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False,
    )


if __name__ == "__main__":
    run_app()
