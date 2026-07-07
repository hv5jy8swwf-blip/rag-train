#!/usr/bin/env python
"""
step1_ingest_knowledge.py v2 - 将宝安区企业政策知识库入库到Milvus
只取前200条QA对用于构建原型
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import RAGConfig
from src.pipeline import RAGPipeline
from src.ingestion import load_csv_qa_pairs
from src.ingestion import ChunkEngine

def main():
    config = RAGConfig()
    config.raw_data_dir = "data/raw"
    config.vector_store_type = "milvus_lite"
    config.milvus_lite_path = "data/processed/milvus.db"
    config.chunk_cache_path = "data/processed/chunks.json"

    # 只加载前200条问答对
    csv_path = os.path.join(config.raw_data_dir, "knowledge_base.csv")
    all_docs = load_csv_qa_pairs(csv_path)
    docs = all_docs[:200]
    print(f"使用前 {len(docs)} 条QA对构建索引")

    # 分块
    engine = ChunkEngine(config.chunk_size, config.chunk_overlap)
    chunks = engine.process(docs)
    engine.save(chunks, config.chunk_cache_path)
    print(f"共 {len(chunks)} 个chunks")

    # 向量化并入库
    from src.embeddings import EmbeddingModel
    emb_model = EmbeddingModel(
        config.embedding_model_name, config.device,
        use_ollama=config.use_ollama,
        ollama_base_url=config.ollama_base_url,
    )
    from src.vector_store import VectorStore
    vs = VectorStore(
        dim=emb_model.dim,
        store_type=config.vector_store_type,
        lite_db_path=config.milvus_lite_path,
    )

    import time
    batch_size = 10
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i+batch_size]
        embs = emb_model.encode(batch)
        vs.build(embs, batch)
        print(f"  入库 {min(i+batch_size, len(chunks))}/{len(chunks)} ...")
        time.sleep(0.3)  # 略微限速，避免Ollama过载

    vs.close()
    print("\n✅ 知识库入库完成！")

    # 测试查询
    pipeline = RAGPipeline(config)
    try:
        pipeline.ingest = lambda: None  # 跳过重新入库
        pipeline.retriever.index_built = True

        test_queries = [
            "中小企业有什么支持政策？",
            "企业上市有什么奖励？",
            "人才住房有什么政策？",
        ]
        for q in test_queries:
            print(f"\n{'='*60}")
            print(f"Q: {q}")
            result = pipeline.query_with_context(q)
            print(f"A: {result['answer']}")
            print(f"召回文档数: {len(result['contexts'])}")
            print(f"相似度分数: {[f'{s:.4f}' for s in result['scores']]}")
    finally:
        pipeline.close()

if __name__ == "__main__":
    main()
