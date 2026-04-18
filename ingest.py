from dataset_loader import load_dataset
import chromadb
import json
import sys
from embeddings import ArabicEmbedder
from bm25_search import BM25Index
from config import CHROMA_COLLECTION_NAME, VECTOR_DB_PATH, DEBUG_INGEST

DATASET_PATH = "dataset/dataset.json"


def safe_console_print(value) -> None:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    encoding = sys.stdout.encoding or "utf-8"
    safe = text.encode(encoding, errors="backslashreplace").decode(encoding, errors="ignore")
    print(safe)


def load_bm25_index(bm25: BM25Index | None = None) -> BM25Index:
    idx = bm25 or BM25Index()
    try:
        import pickle

        with open("bm25_index.pkl", "rb") as f:
            loaded = pickle.load(f)
        idx.index = loaded.index
        idx.chunks = loaded.chunks
        idx.tokenized = loaded.tokenized
    except FileNotFoundError:
        pass
    return idx


def run_ingest():
    print("Loading dataset...")
    chunks = load_dataset(DATASET_PATH)
    dataset = chunks
    if DEBUG_INGEST:
        print("\n========== DEBUG: DATASET ==========")
        print(f"Dataset size: {len(dataset)}")
        if dataset:
            safe_console_print(dataset[0])

    print(f"Total chunks: {len(chunks)}")
    if not chunks:
        raise ValueError(
            "dataset.json is empty. Build dataset first using data_pipeline/build_dataset.py."
        )
    print("Sample chunk metadata:")
    safe_console_print(chunks[0]["metadata"])
    print("Sample chunk text preview:")
    safe_console_print(chunks[0]["text"][:200])

    embedder = ArabicEmbedder()
    texts = [c["text"] for c in chunks]

    print("Creating embeddings...")
    embeddings = embedder.encode_passages(texts)
    print(f"Embeddings shape: {embeddings.shape}")

    print("Building BM25...")
    bm25 = BM25Index()
    bm25.build(chunks)

    import pickle

    with open("bm25_index.pkl", "wb") as f:
        pickle.dump(bm25, f)

    client = chromadb.PersistentClient(path=str(VECTOR_DB_PATH))

    try:
        client.delete_collection(CHROMA_COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(CHROMA_COLLECTION_NAME)

    collection.add(
        ids=[f"id_{i}" for i in range(len(chunks))],
        embeddings=embeddings.tolist(),
        documents=texts,
        metadatas=[c["metadata"] for c in chunks],
    )
    if DEBUG_INGEST:
        print("\n========== DEBUG: CHROMA ==========")
        print(f"Stored count: {collection.count()}")
    print(f"Chroma stored docs: {collection.count()}")
    sample = collection.get(limit=1, include=["documents", "metadatas"])
    if sample.get("documents") and sample["documents"]:
        print("Stored doc preview:")
        safe_console_print(sample["documents"][0][:200])
        print("Stored metadata preview:")
        safe_console_print(sample["metadatas"][0])

    print("Ingestion complete.")


if __name__ == "__main__":
    run_ingest()

