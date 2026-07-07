from dataclasses import dataclass, field
from typing import Optional


@dataclass
class RAGConfig:
    # Embedding
    embedding_model_name: str = "nomic-embed-text"  # 使用Ollama的嵌入模型
    embedding_dim: int = 768
    device: str = "cpu"

    # Chunking
    chunk_size: int = 512  # 中文文本适当增大块大小
    chunk_overlap: int = 64

    # Retriever
    top_k: int = 3
    retrieval_score_threshold: float = 0.5

    # Generator
    generator_model_name: str = "Qwen/Qwen2-0.5B-Instruct"
    max_new_tokens: int = 512
    temperature: float = 0.3

    # Training
    learning_rate: float = 2e-5
    num_epochs: int = 3
    batch_size: int = 8
    gradient_accumulation_steps: int = 2
    warmup_steps: int = 100
    logging_steps: int = 10
    save_steps: int = 500
    output_dir: str = "models/rag_checkpoint"

    # Paths
    raw_data_dir: str = "data/raw"
    processed_data_dir: str = "data/processed"
    chunk_cache_path: str = "data/processed/chunks.json"

    # Milvus
    vector_store_type: str = "milvus_lite"  # "milvus" | "milvus_lite"
    milvus_host: str = "localhost"
    milvus_port: str = "19530"
    milvus_collection: str = "rag_chunks"
    milvus_lite_path: str = "data/processed/milvus.db"

    # Generation
    use_ollama: bool = True
    ollama_model: str = "qwen2.5:7b"
    ollama_base_url: str = "http://localhost:11434"
    ollama_embedding_model: str = "nomic-embed-text"
