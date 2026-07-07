#!/usr/bin/env python
"""
step1_ingest.py - 高效版：直接通过Ollama嵌入并入库Milvus
"""
import csv, json, os, sys, time

# ---- 配置 ----
CSV_PATH = "data/raw/knowledge_base.csv"
MILVUS_DB = "data/processed/milvus.db"
CHUNKS_CACHE = "data/processed/chunks.json"
COLLECTION = "rag_chunks"
MAX_QA = 200  # 取前200条QA对覆盖更多政策

# ---- 1. 读取CSV ----
encodings = ["gbk", "gb2312", "utf-8"]
qa_pairs = []
for enc in encodings:
    try:
        with open(CSV_PATH, "r", encoding=enc) as f:
            reader = csv.DictReader(f)
            for row in reader:
                q = row.get("question", "").strip()
                a = row.get("answer", "").strip()
                if q and a:
                    qa_pairs.append(f"[问题] {q}\n[回答] {a}")
                if len(qa_pairs) >= MAX_QA:
                    break
        print(f"✓ 读取 {len(qa_pairs)} 条QA对 (编码: {enc})")
        break
    except (UnicodeDecodeError, UnicodeError):
        continue

# 保存chunks
os.makedirs("data/processed", exist_ok=True)
with open(CHUNKS_CACHE, "w", encoding="utf-8") as f:
    json.dump(qa_pairs, f, ensure_ascii=False, indent=2)
print(f"✓ 已保存 {len(qa_pairs)} 个chunks到 {CHUNKS_CACHE}")

# ---- 2. 批量嵌入 ----
def get_embedding(text, model="nomic-embed-text"):
    import requests
    resp = requests.post(
        "http://localhost:11434/api/embeddings",
        json={"model": model, "prompt": text},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()["embedding"]

print("开始向量化...")
all_vectors = []
for i, doc in enumerate(qa_pairs):
    vec = get_embedding(doc)
    all_vectors.append(vec)
    if (i+1) % 10 == 0:
        print(f"  已嵌入 {i+1}/{len(qa_pairs)}...")
print(f"✓ 向量化完成，维度: {len(all_vectors[0])}")

# ---- 3. 清空旧库并重建 ----
from pymilvus import MilvusClient, DataType

import shutil
if os.path.exists(MILVUS_DB):
    if os.path.isdir(MILVUS_DB):
        shutil.rmtree(MILVUS_DB)
    else:
        os.remove(MILVUS_DB)

client = MilvusClient(MILVUS_DB)
print("✓ Milvus Lite 已连接")

# 清空已有集合
if client.has_collection(COLLECTION):
    client.drop_collection(COLLECTION)

schema = MilvusClient.create_schema(auto_id=True, enable_dynamic_field=False)
schema.add_field("id", DataType.INT64, is_primary=True)
schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=len(all_vectors[0]))
schema.add_field("text", DataType.VARCHAR, max_length=65535)

index_params = client.prepare_index_params()
index_params.add_index("embedding", metric_type="COSINE", index_type="IVF_FLAT", params={"nlist": 128})

client.create_collection(collection_name=COLLECTION, schema=schema, index_params=index_params)
print("✓ 集合已创建")

# ---- 4. 写入向量 ----
data = [
    {"embedding": all_vectors[i], "text": qa_pairs[i]}
    for i in range(len(qa_pairs))
]
client.insert(COLLECTION, data)
print(f"✓ 已插入 {len(data)} 条向量到Milvus")

client.close()
print("\n✅ 知识库入库完成！")
print(f"  - QA对数: {len(qa_pairs)}")
print(f"  - 向量维度: {len(all_vectors[0])}")
print(f"  - Milvus DB: {MILVUS_DB}")
