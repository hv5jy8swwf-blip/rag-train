"""migrate_milvus.py — 从 Milvus Lite 迁移到 Milvus Standalone"""
import json, time
from pymilvus import MilvusClient

# ===== 源：Milvus Lite =====
SRC_DB = "data/processed/milvus.db"
DST_URI = "http://localhost:19530"
COLLECTION = "rag_chunks"
DIM = 1024

print("📖 读取 Milvus Lite...")
src = MilvusClient(SRC_DB)
stats = src.get_collection_stats(COLLECTION)
total = stats.get("row_count", 0)
print(f"   共 {total} 条数据")

# 分批读取所有数据
batch_size = 100
all_data = []
for offset in range(0, total, batch_size):
    ids = [r["id"] for r in src.query(COLLECTION, limit=batch_size, offset=offset, output_fields=["text", "vector"])]
    # actually let's query properly
    pass

# 使用 query 遍历
rows = src.query(COLLECTION, limit=total, output_fields=["text", "vector"])
print(f"   读取 {len(rows)} 条完成")

# ===== 目标：Milvus Standalone =====
print("\n📦 连接目标 Milvus...")
dst = MilvusClient(DST_URI)

# 检查/创建集合
if dst.has_collection(COLLECTION):
    print(f"   集合 {COLLECTION} 已存在，删除重建")
    dst.drop_collection(COLLECTION)

from pymilvus import CollectionSchema, FieldSchema, DataType
schema = CollectionSchema([
    FieldSchema("id", DataType.INT64, is_primary=True, auto_id=True),
    FieldSchema("text", DataType.VARCHAR, max_length=65535),
    FieldSchema("vector", DataType.FLOAT_VECTOR, dim=DIM),
])
dst.create_collection(COLLECTION, schema=schema, metric_type="COSINE", enable_dynamic_field=True)
print(f"   集合创建完成")

# 分批插入
inserted = 0
for i in range(0, len(rows), batch_size):
    batch = rows[i:i+batch_size]
    data = [{"text": r["text"], "vector": r["vector"]} for r in batch]
    dst.insert(COLLECTION, data)
    inserted += len(batch)
    print(f"   插入 {inserted}/{len(rows)}...")

# 创建索引（必须才能加载查询）
print("   🔧 创建向量索引...")
from pymilvus.milvus_client.index import IndexParams
params = IndexParams()
params.add_index(field_name="vector", index_type="IVF_FLAT", metric_type="COSINE", nlist=128)
dst.create_index(COLLECTION, params)
print("   索引创建完成")

# 加载集合
print("   📥 加载集合...")
dst.load_collection(COLLECTION)

new_stats = dst.get_collection_stats(COLLECTION)
print(f"\n✅ 迁移完成！目标 Milvus 共 {new_stats.get('row_count',0)} 条数据")
