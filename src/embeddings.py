from typing import List, Optional

import numpy as np
import requests
from sentence_transformers import SentenceTransformer


class EmbeddingModel:
    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5", device: str = "cpu",
                 use_ollama: bool = False, ollama_base_url: str = "http://localhost:11434"):
        self.model_name = model_name
        self.use_ollama = use_ollama
        self.ollama_base_url = ollama_base_url.rstrip("/")

        if use_ollama:
            # Ollama embedding model
            self.dim = self._get_ollama_dim()
        else:
            self.model = SentenceTransformer(model_name, device=device)
            self.dim = self.model.get_sentence_embedding_dimension()

    def _get_ollama_dim(self) -> int:
        """Get embedding dimension from Ollama model"""
        test_emb = self._ollama_encode(["test"])
        return len(test_emb[0])

    def _ollama_encode(self, texts: List[str]) -> np.ndarray:
        embeddings = []
        for text in texts:
            resp = requests.post(
                f"{self.ollama_base_url}/api/embeddings",
                json={"model": self.model_name, "prompt": text},
                timeout=30,
            )
            resp.raise_for_status()
            embeddings.append(resp.json()["embedding"])
        return np.array(embeddings, dtype=np.float32)

    def encode(self, texts: List[str], show_progress: bool = True) -> np.ndarray:
        if self.use_ollama:
            return self._ollama_encode(texts)
        return self.model.encode(
            texts,
            show_progress_bar=show_progress,
            normalize_embeddings=True,
        )

    def encode_query(self, query: str) -> np.ndarray:
        return self.encode([query], show_progress=False)[0]
