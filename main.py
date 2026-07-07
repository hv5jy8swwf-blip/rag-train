import argparse
import json
import sys

from config import RAGConfig
from src.ingestion import load_documents
from src.pipeline import RAGPipeline
from src.trainer import RAGTrainer, TrainExample


def cmd_ingest(config: RAGConfig):
    pipeline = RAGPipeline(config)
    try:
        pipeline.ingest()
        print("Ingestion complete")
    finally:
        pipeline.close()


def cmd_query(config: RAGConfig):
    pipeline = RAGPipeline(config)
    pipeline.ingest()
    print("RAG pipeline ready. Type 'exit' to quit.")
    try:
        while True:
            question = input("\nQuestion: ").strip()
            if question.lower() in ("exit", "quit"):
                break
            if not question:
                continue
            result = pipeline.query_with_context(question)
            print(f"\nAnswer: {result['answer']}")
            print(f"\nRetrieved contexts (scores: {[f'{s:.3f}' for s in result['scores']]}):")
            for i, ctx in enumerate(result["contexts"]):
                print(f"  [{i+1}] {ctx[:120]}...")
    finally:
        pipeline.close()


def cmd_train(config: RAGConfig):
    pipeline = RAGPipeline(config)
    try:
        pipeline.ingest()

        raw_dir = config.raw_data_dir
        docs = load_documents(raw_dir)

        if not docs:
            print("No documents found. Generating synthetic sample data...")
            sample_texts = [
                "检索增强生成（RAG）是一种结合检索和生成的自然语言处理方法。它通过检索外部知识库中的相关文档来增强大语言模型的生成能力。RAG可以有效减少模型幻觉问题。",
                "RAG系统通常包含几个核心组件：文档解析器将原始文档转换为可处理的文本块；嵌入模型将文本转换为向量表示；向量数据库存储和检索相似向量；生成模型基于检索结果生成答案。",
                "在训练RAG系统时，可以分别优化检索器和生成器。检索器的优化目标是提高召回率和精确率。生成器的优化目标是生成更准确、更相关的答案。端到端训练可以进一步提升整体性能。",
                "向量数据库是RAG系统的核心组件之一。Milvus是一款开源的向量数据库，支持海量向量数据的存储和高效检索。它提供了丰富的索引类型和距离度量方式。",
                "sentence-transformers是一个将句子映射到密集向量的库。BGE模型是专门为检索任务优化的中文嵌入模型。通过对比学习训练，这些模型能够将语义相似的文本映射到相近的向量空间中。",
            ]
            for i, text in enumerate(sample_texts):
                with open(f"{config.raw_data_dir}/sample_{i}.txt", "w", encoding="utf-8") as f:
                    f.write(text)
            docs = load_documents(raw_dir)

        synthetic_examples = RAGTrainer.generate_synthetic_data(docs, num_examples=20)

        trainer = RAGTrainer(
            retriever=pipeline.retriever,
            model_name=config.generator_model_name,
            device=config.device,
            lr=config.learning_rate,
            num_epochs=config.num_epochs,
            batch_size=config.batch_size,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            warmup_steps=config.warmup_steps,
            output_dir=config.output_dir,
        )

        trained_model = trainer.train(synthetic_examples)
        print(f"\nTraining complete. Model saved to {config.output_dir}")
    finally:
        pipeline.close()


def cmd_eval(config: RAGConfig):
    pipeline = RAGPipeline(config)
    try:
        pipeline.ingest()

        test_questions = [
            "什么是RAG？",
            "RAG系统的核心组件有哪些？",
            "向量数据库是什么？",
            "BGE模型有什么特点？",
        ]

        for q in test_questions:
            result = pipeline.query_with_context(q)
            print(f"\n{'='*60}")
            print(f"Q: {q}")
            print(f"A: {result['answer']}")
            print(f"Scores: {[f'{s:.3f}' for s in result['scores']]}")
    finally:
        pipeline.close()


def main():
    parser = argparse.ArgumentParser(description="RAG Training Project")
    parser.add_argument("command", choices=["ingest", "query", "train", "eval"], help="Command to run")
    parser.add_argument("--config", default=None, help="Path to config JSON file (optional)")
    args = parser.parse_args()

    config = RAGConfig()
    if args.config:
        with open(args.config, "r", encoding="utf-8") as f:
            overrides = json.load(f)
        for k, v in overrides.items():
            if hasattr(config, k):
                setattr(config, k, v)

    commands = {
        "ingest": cmd_ingest,
        "query": cmd_query,
        "train": cmd_train,
        "eval": cmd_eval,
    }
    commands[args.command](config)


if __name__ == "__main__":
    main()
