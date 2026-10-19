
import os
from pathlib import Path

from dotenv import load_dotenv
from qdrant_client import QdrantClient

from llama_index.core import (
    Settings,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.node_parser import (
    HierarchicalNodeParser,
    SentenceWindowNodeParser,
    get_leaf_nodes,
)
from llama_index.core.postprocessor import MetadataReplacementPostProcessor
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import AutoMergingRetriever
from llama_index.vector_stores.qdrant import QdrantVectorStore


load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")

SENTENCE_COLLECTION = os.getenv(
    "SENTENCE_COLLECTION_NAME",
    "sentence_windows_full",
)
AUTO_MERGING_COLLECTION = os.getenv(
    "AUTO_MERGING_COLLECTION_NAME",
    "auto_merging_full",
)

WINDOW_SIZE = 3
SENTENCE_TOP_K = 3
AUTO_MERGING_TOP_K = 12
AUTO_MERGING_THRESHOLD = 0.5


def _get_qdrant():
    return QdrantClient(url=QDRANT_URL)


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

    client = _get_qdrant()

    if client.collection_exists(SENTENCE_COLLECTION):
        info = client.get_collection(SENTENCE_COLLECTION)

        if info.points_count and info.points_count > 0:
            print(
                f"Loading sentence-window collection: "
                f"{SENTENCE_COLLECTION} ({info.points_count} points)"
            )

            vector_store = QdrantVectorStore(
                client=client,
                collection_name=SENTENCE_COLLECTION,
            )

            return VectorStoreIndex.from_vector_store(
                vector_store=vector_store,
                embed_model=embed_model,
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
        collection_name=SENTENCE_COLLECTION,
    )

    storage_context = StorageContext.from_defaults(
        vector_store=vector_store,
    )

    index = VectorStoreIndex(
        nodes,
        storage_context=storage_context,
        embed_model=embed_model,
        show_progress=True,
    )

    info = client.get_collection(SENTENCE_COLLECTION)
    print(
        f"Sentence-window indexing complete: "
        f"{info.points_count} points."
    )

    return index


def get_sentence_window_query_engine(index):
    retriever = index.as_retriever(
        similarity_top_k=SENTENCE_TOP_K,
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



def build_automerging_index(
    documents,
    llm,
    embed_model,
    save_dir,
    chunk_sizes=None,
):
    Settings.llm = llm
    Settings.embed_model = embed_model

    if not documents:
        raise ValueError("No documents provided for indexing.")

    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    client = _get_qdrant()

    if client.collection_exists(AUTO_MERGING_COLLECTION):
        info = client.get_collection(AUTO_MERGING_COLLECTION)

        if info.points_count and info.points_count > 0:
            if not all(
                (save_path / name).is_file()
                for name in ("docstore.json", "index_store.json")
            ):
                raise FileNotFoundError(
                    f"Collection '{AUTO_MERGING_COLLECTION}' contains vectors, "
                    f"but its parent document store is missing from {save_path}. "
                    "Restore the saved index or set AUTO_MERGING_COLLECTION_NAME "
                    "to a fresh collection name to rebuild without deleting existing vectors."
                )

            vector_store = QdrantVectorStore(
                client=client,
                collection_name=AUTO_MERGING_COLLECTION,
            )
            storage_context = StorageContext.from_defaults(
                persist_dir=str(save_path),
                vector_store=vector_store,
            )
            print(f"Loading Auto-Merging collection: {AUTO_MERGING_COLLECTION}")
            return load_index_from_storage(
                storage_context,
                embed_model=embed_model,
            )

    chunk_sizes = chunk_sizes or [2048, 512, 128]

    node_parser = HierarchicalNodeParser.from_defaults(
        chunk_sizes=chunk_sizes,
    )

    print("Building hierarchical nodes...")
    nodes = node_parser.get_nodes_from_documents(documents)
    leaf_nodes = get_leaf_nodes(nodes)

    if not leaf_nodes:
        raise ValueError("Hierarchical parsing produced no leaf nodes.")

    print(
        f"Created {len(nodes)} total nodes, "
        f"including {len(leaf_nodes)} leaf nodes."
    )

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=AUTO_MERGING_COLLECTION,
    )

    storage_context = StorageContext.from_defaults(
        vector_store=vector_store,
    )

    storage_context.docstore.add_documents(nodes)

    index = VectorStoreIndex(
        leaf_nodes,
        storage_context=storage_context,
        embed_model=embed_model,
        show_progress=True,
    )

    index.storage_context.persist(
        persist_dir=str(save_path),
    )

    info = client.get_collection(AUTO_MERGING_COLLECTION)
    print(
        f"Auto-Merging indexing complete: {info.points_count} points."
    )

    return index



def get_automerging_query_engine(
    automerging_index,
    similarity_top_k=AUTO_MERGING_TOP_K,
    merge_threshold=AUTO_MERGING_THRESHOLD,
):
    base_retriever = automerging_index.as_retriever(
        similarity_top_k=similarity_top_k,
    )

    retriever = AutoMergingRetriever(
        base_retriever,
        automerging_index.storage_context,
        simple_ratio_thresh=merge_threshold,
        verbose=True,
    )

    return RetrieverQueryEngine.from_args(
        retriever=retriever,
        streaming=True,
    )
