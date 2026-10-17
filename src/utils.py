import os

from qdrant_client import QdrantClient
from llama_index.core import Settings, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceWindowNodeParser
from llama_index.core.postprocessor import MetadataReplacementPostProcessor
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.vector_stores.qdrant import QdrantVectorStore


QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = os.getenv(
    "QDRANT_COLLECTION_NAME",
    "sentence_windows_test",
)
WINDOW_SIZE = 3
TOP_K = 3


def build_sentence_window_index(
    documents,
    llm,
    embed_model,
    save_dir=None,
):
    Settings.llm = llm
    Settings.embed_model = embed_model

    if not documents:
        raise ValueError("No documents provided for indexing.")

    client = QdrantClient(url=QDRANT_URL)

    if client.collection_exists(COLLECTION_NAME):
        info = client.get_collection(COLLECTION_NAME)

        if info.points_count and info.points_count > 0:
            print(
                f"Loading existing Qdrant collection: "
                f"{COLLECTION_NAME} ({info.points_count} points)"
            )

            vector_store = QdrantVectorStore(
                client=client,
                collection_name=COLLECTION_NAME,
            )

            return VectorStoreIndex.from_vector_store(
                vector_store=vector_store,
                embed_model=embed_model,
            )

        print(
            f"Collection {COLLECTION_NAME} exists but is empty. "
            "Building the index."
        )

    node_parser = SentenceWindowNodeParser.from_defaults(
        window_size=WINDOW_SIZE,
        window_metadata_key="window",
        original_text_metadata_key="original_text",
    )

    print(f"Parsing {len(documents)} documents into sentence nodes...")
    nodes = node_parser.get_nodes_from_documents(documents)
    print(f"Created {len(nodes)} sentence nodes.")

    if not nodes:
        raise ValueError("Sentence parsing produced no nodes.")

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
    )

    storage_context = StorageContext.from_defaults(
        vector_store=vector_store,
    )

    print(
        f"Embedding and indexing nodes in Qdrant "
        f"collection '{COLLECTION_NAME}'..."
    )

    index = VectorStoreIndex(
        nodes,
        storage_context=storage_context,
        embed_model=embed_model,
        show_progress=True,
    )

    info = client.get_collection(COLLECTION_NAME)
    print(
        f"Indexing complete: {COLLECTION_NAME} "
        f"now contains {info.points_count} points."
    )

    return index


def get_sentence_window_query_engine(index):
    retriever = index.as_retriever(
        similarity_top_k=TOP_K,
    )

    return RetrieverQueryEngine.from_args(
        retriever=retriever,
        node_postprocessors=[
            MetadataReplacementPostProcessor(
                target_metadata_key="window",
            )
        ],
        streaming=True,
    )
