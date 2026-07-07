#!/usr/bin/env python
"""调试检索：查看检索到的文档内容"""
import json
import requests
from pymilvus import MilvusClient

COLLECTION = "rag_chunks"
MILVUS_DB = "data/processed/milvus.db"
client = MilvusClient(MILVUS_DB)
client.load_collection(COLLECTION)

def get_embedding(text):
    resp = requests.post("http://localhost:11434/api/embeddings",
        json={"model": "nomic-embed-text", "prompt": text}, timeout=30)
    return resp.json()["embedding"]

queries = [
    "专精特新企业的申报条件是什么？",
    "宝安区对研发投入有什么补贴？",
    "人才住房政策有哪些？",
]
for q in queries:
    vec = get_embedding(q)
    results = client.search(COLLECTION, [vec], limit=3, output_fields=["text"], metric_type="COSINE")
    print(f"\nQ: {q}")
    for i, hit in enumerate(results[0]):
        text = hit["entity"]["text"]
        print(f"\n  [{i+1}] score={hit['distance']:.4f}")
        print(f"  {text[:200]}...")
client.close()
