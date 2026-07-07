#!/usr/bin/env python
"""
step1a_precompute_embeddings.py - 预计算向量并保存到npy文件
"""
import csv, json, os, sys, time
import requests
import numpy as np

CSV_PATH = "data/raw/knowledge_base.csv"
MAX_QA = 200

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

os.makedirs("data/processed", exist_ok=True)

# 保存文本
with open("data/processed/chunks.json", "w", encoding="utf-8") as f:
    json.dump(qa_pairs, f, ensure_ascii=False, indent=2)

# ---- 2. 向量化（每批10条） ----
def embed_batch(texts, model="bge-m3"):
    """批量嵌入Ollama (使用并行请求)"""
    import concurrent.futures
    results = [None] * len(texts)
    def get_emb(i, t):
        resp = requests.post(
            "http://localhost:11434/api/embeddings",
            json={"model": model, "prompt": t},
            timeout=60,
        )
        resp.raise_for_status()
        return i, resp.json()["embedding"]
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        futures = [pool.submit(get_emb, i, t) for i, t in enumerate(texts)]
        for f in concurrent.futures.as_completed(futures):
            i, vec = f.result()
            results[i] = vec
    return results

print(f"开始向量化 {len(qa_pairs)} 条文本（并发5线程）...")
all_vectors = embed_batch(qa_pairs)
print(f"✓ 向量化完成，维度: {len(all_vectors[0])}")

# 保存向量
np.save("data/processed/embeddings.npy", np.array(all_vectors, dtype=np.float32))
print(f"✓ 向量已保存到 data/processed/embeddings.npy")

# 保存一些信息备忘
meta = {"count": len(qa_pairs), "dim": len(all_vectors[0]), "model": "nomic-embed-text"}
with open("data/processed/embeddings_meta.json", "w") as f:
    json.dump(meta, f)

print(f"\n✅ 完成！共 {len(qa_pairs)} 条，维度 {len(all_vectors[0])}")
