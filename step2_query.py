#!/usr/bin/env python
"""
step2_query.py - RAG问答测试脚本（Milvus检索 + Qwen2.5:7B生成）
"""
import json, os, sys
import requests
from pymilvus import MilvusClient

COLLECTION = "rag_chunks"
MILVUS_DB = "data/processed/milvus.db"
TOP_K = 3
EMBED_MODEL = "bge-m3"
LLM_MODEL = "qwen2.5:7b"
OLLAMA_URL = "http://localhost:11434"

client = MilvusClient(MILVUS_DB)
client.load_collection(COLLECTION)

def get_embedding(text):
    resp = requests.post(f"{OLLAMA_URL}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": text}, timeout=180)
    resp.raise_for_status()
    return resp.json()["embedding"]

def search(query, top_k=TOP_K):
    vec = get_embedding(query)
    results = client.search(
        collection_name=COLLECTION, data=[vec],
        limit=top_k, output_fields=["text"], metric_type="COSINE")
    docs = []
    for hit in results[0]:
        docs.append({"content": hit["entity"]["text"], "score": hit["distance"]})
    return docs

def rag_answer(query):
    docs = search(query)
    if not docs:
        return "知识库暂无相关信息", [], []

    context = "\n\n".join([f"[{i+1}] {d['content']}" for i, d in enumerate(docs)])
    prompt = f"""你是一个专业的宝安区政府政策问答助手。请严格根据以下参考信息回答问题。

参考信息：
{context}

问题：{query}

回答要求：
1. 严格基于参考信息回答，不要编造不存在的信息
2. 如果参考信息中没有相关内容，请如实说"知识库暂无相关信息"
3. 回答要简洁清晰，分点说明
4. 涉及金额、比例、条件等关键数据要准确

回答："""

    resp = requests.post(f"{OLLAMA_URL}/api/generate",
        json={"model": LLM_MODEL, "prompt": prompt, "stream": False, "temperature": 0.3, "max_tokens": 1024},
        timeout=180)
    resp.raise_for_status()
    answer = resp.json()["response"]
    return answer, [d["content"] for d in docs], [d["score"] for d in docs]

# 测试
test_questions = [
    "中小企业有什么支持政策？",
    "企业上市有什么奖励政策？",
    "专精特新企业的申报条件是什么？",
    "宝安区对研发投入有什么补贴？",
    "人才住房政策有哪些？",
]

print("=" * 60)
print("宝安区企业政策RAG - 测试问答")
print("=" * 60)

for q in test_questions:
    print(f"\nQ: {q}")
    ans, ctxs, scores = rag_answer(q)
    print(f"A: {ans}")
    print(f"[召回{len(ctxs)}条, 分数: {[f'{s:.4f}' for s in scores]}]")

client.close()
