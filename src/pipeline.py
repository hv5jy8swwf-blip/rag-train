from typing import List, Optional

from src.embeddings import EmbeddingModel
from src.generator import Generator, OllamaGenerator, build_rag_prompt
from src.ingestion import ChunkEngine, load_documents
from src.retriever import Retriever
from src.vector_store import VectorStore
from config import RAGConfig


class RAGPipeline:
    def __init__(self, config: RAGConfig):
        self.config = config
        self._generator = None
        self.embedding_model = EmbeddingModel(
            config.embedding_model_name, config.device,
            use_ollama=config.use_ollama,
            ollama_base_url=config.ollama_base_url,
        )
        self.vector_store = VectorStore(
            dim=config.embedding_dim,
            store_type=config.vector_store_type,
            host=config.milvus_host,
            port=config.milvus_port,
            collection_name=config.milvus_collection,
            lite_db_path=config.milvus_lite_path,
        )
        self.retriever = Retriever(self.embedding_model, self.vector_store, config.top_k)

    @property
    def generator(self):
        if self._generator is None:
            if self.config.use_ollama:
                self._generator = OllamaGenerator(self.config.ollama_model, self.config.ollama_base_url)
            else:
                self._generator = Generator(
                    self.config.generator_model_name,
                    self.config.device,
                    self.config.max_new_tokens,
                    self.config.temperature,
                )
        return self._generator

    def ingest(self, raw_dir: Optional[str] = None):
        raw_dir = raw_dir or self.config.raw_data_dir
        docs = load_documents(raw_dir)
        engine = ChunkEngine(self.config.chunk_size, self.config.chunk_overlap)
        chunks = engine.process(docs)
        engine.save(chunks, self.config.chunk_cache_path)
        self.retriever.build_index(chunks)
        print(f"Ingested {len(chunks)} chunks from {len(docs)} documents")

    def query(self, question: str) -> str:
        results = self.retriever.retrieve(question)
        contexts = [r[0] for r in results]
        prompt = build_rag_prompt(question, contexts)
        answer = self.generator.generate(prompt)
        return answer

    def query_with_context(self, question: str) -> dict:
        results = self.retriever.retrieve(question)
        contexts = [r[0] for r in results]
        scores = [r[1] for r in results]
        prompt = build_rag_prompt(question, contexts)
        answer = self.generator.generate(prompt)
        return {"question": question, "answer": answer, "contexts": contexts, "scores": scores}

    def close(self):
        self.vector_store.close()
