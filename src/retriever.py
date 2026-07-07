from typing import List, Tuple

import numpy as np

from src.embeddings import EmbeddingModel
from src.vector_store import VectorStore


class Retriever:
    def __init__(self, embedding_model: EmbeddingModel, vector_store: VectorStore, top_k: int = 3):
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.top_k = top_k

    def retrieve(self, query: str) -> List[Tuple[str, float]]:
        query_emb = self.embedding_model.encode_query(query)
        return self.vector_store.search(query_emb, self.top_k)

    def retrieve_with_scores(self, query: str) -> List[Tuple[str, float]]:
        return self.retrieve(query)

    def build_index(self, chunks: List[str]):
        embeddings = self.embedding_model.encode(chunks)
        self.vector_store.build(embeddings, chunks)
