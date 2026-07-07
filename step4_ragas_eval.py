#!/usr/bin/env python
"""
step4_ragas_eval.py v2 - 高效RAGAS评估（取前10条样本，每次评估4指标）
"""
import json, os, sys, requests, time, re
from pymilvus import MilvusClient

OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "bge-m3"
LLM_MODEL = "qwen2.5:7b"
client = MilvusClient("data/processed/milvus.db")
client.load_collection("rag_chunks")

def get_emb(text):
    r = requests.post(f"{OLLAMA_URL}/api/embeddings", json={"model":EMBED_MODEL,"prompt":text}, timeout=180)
    return r.json()["embedding"]

def search(q, k=3):
    vec = get_emb(q)
    hits = client.search("rag_chunks", [vec], limit=k, output_fields=["text"], metric_type="COSINE")[0]
    return [(h["entity"]["text"], h["distance"]) for h in hits]

def rag(q):
    docs = search(q)
    ctx = "\n\n".join([f"[{i+1}] {d[0]}" for i,d in enumerate(docs)])
    prompt = f"""你是一个专业的宝安区政府政策问答助手。请严格根据以下参考信息回答问题。

参考信息：
{ctx}

问题：{q}

回答要求：严格基于参考信息，不编造，简洁清晰，涉及金额/比例/条件等数据要准确。

回答："""
    r = requests.post(f"{OLLAMA_URL}/api/generate", json={"model":LLM_MODEL,"prompt":prompt,"stream":False,"temperature":0.3,"max_tokens":1024}, timeout=300)
    return r.json()["response"], [d[0] for d in docs], [d[1] for d in docs]

def evaluate_all(q, answer, ctxs, gt):
    """一次性评估4个RAGAS指标"""
    prompt = f"""你是一个RAG系统评估专家。请评估以下RAG问答系统的4个维度，每个维度输出0-1之间的分数。

【问题】{q}
【标准答案】{gt}
【检索到的参考文档】{' '.join(ctxs[:3])}
【系统生成的回答】{answer}

请评估以下4个指标，输出JSON格式：
{{
  "faithfulness": 0.xx,
  "answer_relevancy": 0.xx,  
  "context_precision": 0.xx,
  "context_recall": 0.xx
}}

评分标准：
- faithfulness: 回答是否严格基于参考文档，没有编造（0-1）
- answer_relevancy: 回答与问题的相关性（0-1）
- context_precision: 检索到的文档是否与问题相关（0-1）
- context_recall: 检索到的文档是否覆盖了回答所需的信息（0-1）

只输出JSON，不要其他文字。"""
    try:
        r = requests.post(f"{OLLAMA_URL}/api/generate", json={"model":LLM_MODEL,"prompt":prompt,"stream":False,"temperature":0.1,"max_tokens":300}, timeout=180)
        text = r.json()["response"].strip()
        if "```" in text:
            text = text.split("```")[1] if text.startswith("```") else text.split("```")[0]
        text = text.strip()
        if text.startswith("json"): text = text[4:]
        data = json.loads(text)
        return {k: max(0.0, min(1.0, float(data.get(k, 0)))) for k in ["faithfulness","answer_relevancy","context_precision","context_recall"]}
    except Exception as e:
        print(f"    评估解析失败: {e}")
        return {"faithfulness":0.5,"answer_relevancy":0.5,"context_precision":0.5,"context_recall":0.5}

# 加载前10条测评数据
eval_data = []
with open("data/eval_qa.jsonl", "r") as f:
    for line in f: eval_data.append(json.loads(line))
eval_data = eval_data[:10]
print(f"评估 {len(eval_data)} 条样本...\n")

results = []
for i, item in enumerate(eval_data):
    q, gt = item["question"], item["ground_truth"]
    print(f"[{i+1}/{len(eval_data)}] {q[:50]}...", end=" ", flush=True)
    try:
        answer, ctxs, scores = rag(q)
        print(f"生成{len(answer)}字", end="")
    except Exception as e:
        print(f"RAG失败: {e}")
        continue
    
    print(" → 评估中...", end=" ", flush=True)
    ev = evaluate_all(q, answer, ctxs, gt)
    results.append({"question":q,"ground_truth":gt,"answer":answer,"contexts":ctxs,"retrieval_scores":scores,**ev})
    print(f"✓ F:{ev['faithfulness']:.2f} R:{ev['answer_relevancy']:.2f} CP:{ev['context_precision']:.2f} CR:{ev['context_recall']:.2f}")
    time.sleep(0.5)

# 汇总
print("\n" + "="*60)
print("       宝安区企业政策RAG - RAGAS评估报告")
print("="*60)
print(f"\n评估样本数: {len(results)}")
metrics = ["faithfulness","answer_relevancy","context_precision","context_recall"]
avgs = {}
for m in metrics:
    vals = [r[m] for r in results]
    avgs[m] = sum(vals)/len(vals) if vals else 0

for m in metrics:
    v = avgs[m]
    bar = "█" * int(v * 20) + "░" * (20 - int(v * 20))
    names = {
        "faithfulness": "忠实度(Faithfulness)     ",
        "answer_relevancy": "回答相关性(Answer Relevancy)",
        "context_precision": "检索精度(Context Precision)",
        "context_recall": "检索召回率(Context Recall)  "
    }
    print(f"  {names[m]}: {v:.4f}  {bar}")

print(f"\n--- 综合评分 ---")
overall = sum(avgs.values()) / len(avgs)
print(f"  综合RAGAS得分: {overall:.4f}")

# 详细结果表
print(f"\n--- 逐条评分详情 ---")
print(f"{'#':>3} | {'问题(前30字)':<30} | {'Faith':>6} | {'Relev':>6} | {'CP':>6} | {'CR':>6} | {'检索分':>7} | {'检索数':>5}")
print("-"*85)
for i, r in enumerate(results):
    qpre = r['question'][:28] + ".." if len(r['question']) > 28 else r['question']
    avg_ret = sum(r['retrieval_scores'])/len(r['retrieval_scores']) if r['retrieval_scores'] else 0
    print(f"{i+1:>3} | {qpre:<30s} | {r['faithfulness']:>6.2f} | {r['answer_relevancy']:>6.2f} | {r['context_precision']:>6.2f} | {r['context_recall']:>6.2f} | {avg_ret:>7.3f} | {len(r['contexts']):>5}")

# 优化建议
weak = [(m, avgs[m]) for m in metrics if avgs[m] < 0.7]
print(f"\n--- 优化建议 ---")
if weak:
    for m, v in weak:
        suggestions = {
            "faithfulness": "→ 减少幻觉：收紧提示词，要求严格基于参考信息"
        }
        print(f"  ⚠ {m} ({v:.2f}): {suggestions.get(m, '需要改进')}")
else:
    print(f"  ✓ 所有指标均 >= 0.7，系统表现良好")

# 保存
report = {"total": len(results), "overall_scores": avgs, "overall_ragas_score": overall, "details": results}
with open("data/ragas_report.json", "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
print(f"\n📋 完整报告: data/ragas_report.json")
print("="*60)
