#!/usr/bin/env python
"""
step1b_insert_milvus.py - 将预计算的向量插入Milvus Lite
"""
import json, os, sys
import numpy as np
from pymilvus import MilvusClient, DataType

MILVUS_DB = "data/processed/milvus.db"
COLLECTION = "rag_chunks"
VECTORS_PATH = "data/processed/embeddings.npy"
CHUNKS_PATH = "data/processed/chunks.json"

# 加载数据
vectors = np.load(VECTORS_PATH)
with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
    chunks = json.load(f)
dim = vectors.shape[1]
print(f"✓ 加载 {len(chunks)} 条向量, 维度 {dim}")

# 清空旧库
import shutil
if os.path.exists(MILVUS_DB):
    if os.path.isdir(MILVUS_DB):
        shutil.rmtree(MILVUS_DB)
    else:
        os.remove(MILVUS_DB)

client = MilvusClient(MILVUS_DB)
if client.has_collection(COLLECTION):
    client.drop_collection(COLLECTION)

schema = MilvusClient.create_schema(auto_id=True, enable_dynamic_field=False)
schema.add_field("id", DataType.INT64, is_primary=True)
schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=dim)
schema.add_field("text", DataType.VARCHAR, max_length=65535)

index_params = client.prepare_index_params()
index_params.add_index("embedding", metric_type="COSINE", index_type="IVF_FLAT", params={"nlist": 128})
client.create_collection(collection_name=COLLECTION, schema=schema, index_params=index_params)
print("✓ 集合已创建")

# 批量插入（每批50条）
batch_size = 50
for i in range(0, len(chunks), batch_size):
    end = min(i + batch_size, len(chunks))
    data = [
        {"embedding": vectors[j].tolist(), "text": chunks[j]}
        for j in range(i, end)
    ]
    client.insert(COLLECTION, data)
    print(f"  插入 {end}/{len(chunks)} ...")

client.load_collection(COLLECTION)
print(f"\n✅ 入库完成！共 {len(chunks)} 条向量")
client.close()
