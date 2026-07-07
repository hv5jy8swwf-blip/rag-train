import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from config import RAGConfig
from src.ingestion import ChunkEngine, chunk_text, load_documents
from src.vector_store import VectorStore


def test_chunk_text():
    text = "A" * 1000
    chunks = chunk_text(text, chunk_size=256, overlap=32)
    assert len(chunks) >= 3
    assert all(len(c) <= 256 for c in chunks)


def test_chunk_engine_process():
    engine = ChunkEngine(chunk_size=100, overlap=20)
    docs = ["Hello world. " * 10, "Test document. " * 5]
    chunks = engine.process(docs)
    assert len(chunks) > 0


def test_chunk_engine_save_load():
    engine = ChunkEngine()
    chunks = ["chunk1", "chunk2", "chunk3"]

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        path = f.name
        engine.save(chunks, path)

    loaded = ChunkEngine.load(path)
    assert loaded == chunks
    os.unlink(path)


def test_load_documents(tmp_path):
    d = tmp_path / "raw"
    d.mkdir()
    (d / "test.txt").write_text("Hello from txt", encoding="utf-8")
    (d / "test.md").write_text("Hello from md", encoding="utf-8")

    import json
    with open(d / "test.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps({"text": "Hello from jsonl"}, ensure_ascii=False) + "\n")

    docs = load_documents(str(d))
    assert len(docs) == 3


def test_vector_store_milvus_lite(tmp_path):
    db_path = str(tmp_path / "test_milvus.db")
    store = VectorStore(
        dim=4,
        store_type="milvus_lite",
        lite_db_path=db_path,
        collection_name="test_collection",
    )
    try:
        embeddings = np.array([[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8], [0.9, 0.8, 0.7, 0.6]], dtype=np.float32)
        chunks = ["chunk A", "chunk B", "chunk C"]
        store.build(embeddings, chunks)

        query = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
        results = store.search(query, top_k=2)
        assert len(results) == 2
        assert results[0][0] == "chunk A"
    finally:
        store.close()
