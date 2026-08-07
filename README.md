# RAG-Train · 本地 RAG 训练与评测系统

基于向量检索增强生成（RAG）的本地训练与实验系统，覆盖知识库检索的完整闭环：文档解析加载、切分、向量化入库、检索召回、生成样本构造、模型训练与 RAGAS 评测。

## 技术栈

Python · PyTorch · Transformers · sentence-transformers · PyMilvus（Milvus） · jieba · RAGAS

## 处理流程

| 脚本 | 作用 |
|------|------|
| `step1_ingest*.py` | 文档加载与解析 |
| `step1a_precompute.py` | 向量预计算 |
| `step1b_insert_milvus.py` | 向量写入 Milvus |
| `step2_query.py` | 检索召回 |
| `step3_gen*.py` | 构造生成 / 训练样本 |
| `step4_ragas_eval.py` | RAGAS 评测 |
| `step6_report.py` | 生成评测报告 |

## 快速开始

```bash
pip install -r requirements.txt
python main.py --help
```

配置项集中在 `config.py`。评测与报告输出默认写入 `data/`。

## 说明

- 数据目录中的样例为公开数据或本地测试数据，用于流程验证。
- 向量存储依赖 Milvus，可本地以单机模式启动。