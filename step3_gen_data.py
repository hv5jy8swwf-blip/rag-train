#!/usr/bin/env python
"""
step3_gen_data.py v2 - 高效生成数据
策略：知识库已有的530+ QA对直接作为训练数据，LLM只生成变体补足
"""
import csv, json, os, random, sys, requests, time

OLLAMA_URL = "http://localhost:11434"
LLM_MODEL = "qwen2.5:7b"
CSV_PATH = "data/raw/knowledge_base.csv"

# 加载知识库
qa_pairs = []
for enc in ["gbk", "gb2312", "utf-8"]:
    try:
        with open(CSV_PATH, "r", encoding=enc) as f:
            reader = csv.DictReader(f)
            for row in reader:
                q = row.get("question", "").strip()
                a = row.get("answer", "").strip()
                if q and a:
                    qa_pairs.append({"question": q, "answer": a})
        break
    except:
        continue
print(f"知识库: {len(qa_pairs)} 条QA对")

os.makedirs("data", exist_ok=True)
random.seed(42)

# ===== 1. 训练数据：知识库取80条 + LLM生成20条 = 100条 =====
random.shuffle(qa_pairs)
train_base = qa_pairs[:80]
print(f"知识库原文作为训练数据: 80条")

# 用LLM生成20条变体（只调2次LLM，每次10条）
def call_llm(prompt, max_tokens=2048):
    resp = requests.post(f"{OLLAMA_URL}/api/generate", json={
        "model": LLM_MODEL, "prompt": prompt,
        "stream": False, "temperature": 0.8, "max_tokens": max_tokens,
    }, timeout=300)
    resp.raise_for_status()
    return resp.json()["response"].strip()

def parse_json_list(text):
    text = text.strip()
    if "```" in text:
        text = text.split("```")[1] if text.startswith("```") else text.split("```")[0]
    text = text.strip()
    if text.startswith("json"):
        text = text[4:].strip()
    # 修复常见JSON格式问题
    text = text.replace("\\n", " ").replace("\\\"", "'")
    return json.loads(text)

llm_train = []
# 取20条原文做种子，一次生成10条变体
for batch_idx in range(2):
    seeds = qa_pairs[80+batch_idx*10:80+(batch_idx+1)*10]
    seed_text = "\n".join([f"{j+1}. Q: {s['question']} A: {s['answer'][:100]}" for j, s in enumerate(seeds)])
    prompt = f"""你是宝安区政策专家。请基于以下10条问答，生成**10条新的不同角度的问答对**。

内容：
{seed_text}

要求：每条新问题不能与原文完全相同，要换表述或换角度。
输出JSON数组：[{{"question": "...", "answer": "..."}}, ...]
只输出JSON，不要其他文字。"""
    print(f"  批次 {batch_idx+1}/2: 生成10条变体...", end="", flush=True)
    try:
        text = call_llm(prompt)
        items = parse_json_list(text)
        if isinstance(items, dict) and "question" in items:
            items = [items]
        for item in items:
            if item.get("question") and item.get("answer"):
                llm_train.append(item)
        print(f" ✓ 成功 {len(items)}条")
    except Exception as e:
        print(f" ✗ {e}")
    time.sleep(1)

train_data = train_base + llm_train
train_data = train_data[:100]
with open("data/train_qa.jsonl", "w", encoding="utf-8") as f:
    for item in train_data:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")
print(f"✅ 训练数据: data/train_qa.jsonl ({len(train_data)}条, LLM生成了{len(llm_train)}条)")

# ===== 2. 测评数据：直接从知识库取50条 =====
# 每条约200-400字，足够做RAGAS评估
eval_seeds = random.sample(qa_pairs, 50)
eval_data = []
for s in eval_seeds:
    eval_data.append({"question": s["question"], "ground_truth": s["answer"]})

with open("data/eval_qa.jsonl", "w", encoding="utf-8") as f:
    for item in eval_data:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")
print(f"✅ 测评数据: data/eval_qa.jsonl ({len(eval_data)}条)")

# 打印样本
print("\n=== 训练样本 ===")
for item in train_data[:3]:
    print(f"Q: {item['question'][:60]}")
    print(f"A: {item['answer'][:80]}...")

print("\n=== 测评样本 ===")
for item in eval_data[:3]:
    print(f"Q: {item['question'][:60]}")
    print(f"GT: {item['ground_truth'][:80]}...")

print("\n🎉 全部完成！")
