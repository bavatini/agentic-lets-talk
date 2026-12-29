"""Persistent vector-index construction and loading with collision-free chunk IDs."""

import pickle

import chromadb

from src.core.settings import (
    CHECKSUM_PATH,
    CHROMA_PATH,
    CHUNKS_PATH,
    COLLECTION_NAME,
)
from src.rag.documents import dataset_checksum, load_chunks


INDEX_FORMAT = 4


def chunk_id_for(chunk: dict) -> str:
    """Build a collision-free vector store ID scoped by category."""
    category = str(chunk.get("category") or "").strip()
    base = f"{chunk['doc_id']}_{chunk['chunk_idx']}"
    return f"{category}/{base}" if category else base


def load_or_build_index(encoder):
    checksum = f"{dataset_checksum()}:{COLLECTION_NAME}:v{INDEX_FORMAT}"
    saved_checksum = CHECKSUM_PATH.read_text().strip() if CHECKSUM_PATH.exists() else ""

    if checksum == saved_checksum and CHUNKS_PATH.exists():
        print("Loading existing index from disk...")
        chunks = pickle.loads(CHUNKS_PATH.read_bytes())
        database = chromadb.PersistentClient(path=CHROMA_PATH)
        collection = database.get_collection(COLLECTION_NAME)
        print(f"Index loaded — {len(chunks)} chunks.")
        return chunks, database, collection

    print("Building index (first run or dataset changed)...")
    chunks = load_chunks()
    database = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = database.get_or_create_collection(COLLECTION_NAME)
    existing_ids = collection.get(include=[])["ids"]
    if existing_ids:
        collection.delete(ids=existing_ids)
    texts = [chunk["text"] for chunk in chunks]
    ids = [chunk_id_for(chunk) for chunk in chunks]
    metadatas = [
        {key: value for key, value in chunk.items() if key != "text"}
        for chunk in chunks
    ]

    if texts:
        print(f"Embedding {len(texts)} chunks...")
        embeddings = encoder.encode(texts, show_progress_bar=True).tolist()
        collection.add(documents=texts, embeddings=embeddings, ids=ids, metadatas=metadatas)

    CHUNKS_PATH.write_bytes(pickle.dumps(chunks))
    CHECKSUM_PATH.write_text(checksum)
    print("Index built and saved to disk.")
    return chunks, database, collection


if __name__ == "__main__":
    from src.core.semantic import create_encoder

    chunks, _, _ = load_or_build_index(create_encoder())
    print(f"Index ready with {len(chunks)} chunks.")
