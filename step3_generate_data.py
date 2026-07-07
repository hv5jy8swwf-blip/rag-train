#!/usr/bin/env python
"""
step3_generate_data.py - 用Qwen2.5:7B生成：
  1) 100条训练问答对 (data/train_qa.jsonl)
  2) 50条测评数据 (data/eval_qa.jsonl)
"""
import csv, json, os, random, sys, requests, time
import concurrent.futures

OLLAMA_URL = "http://localhost:11434"
LLM_MODEL = "qwen2.5:7b"
CSV_PATH = "data/raw/knowledge_base.csv"
OUT_DIR = "data"
os.makedirs(OUT_DIR, exist_ok=True)

# ---- 1. 加载知识库 ----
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
    except (UnicodeDecodeError, UnicodeError):
        continue

print(f"✓ 知识库加载: {len(qa_pairs)} 条QA对")

# ---- 2. 用Qwen生成变体问答 ----
def call_llm(prompt, max_tokens=1024):
    resp = requests.post(f"{OLLAMA_URL}/api/generate", json={
        "model": LLM_MODEL, "prompt": prompt,
        "stream": False, "temperature": 0.7, "max_tokens": max_tokens,
    }, timeout=120)
    resp.raise_for_status()
    return resp.json()["response"].strip()

TRAIN_PROMPT_TEMPLATE = """你是一个宝安区企业政策专家。请基于以下政策问答对，生成一个**新的不同角度**的问答对。
要求：
1. 新问题要与原问题不同（换角度、换表述、聚焦不同细节）
2. 新答案必须严格基于政策原文，不编造
3. 格式：JSON格式 {{"question": "...", "answer": "..."}}
4. 只输出JSON，不要其他文字

原问答对：
问题：{question}
答案：{answer}

新问答对（JSON）："""

# 随机选100条知识库条目做种子
random.seed(42)
seed_indices = random.sample(range(len(qa_pairs)), min(100, len(qa_pairs)))

def generate_one(idx):
    src = qa_pairs[idx]
    prompt = TRAIN_PROMPT_TEMPLATE.format(question=src["question"], answer=src["answer"])
    try:
        resp_text = call_llm(prompt)
        # 提取JSON
        resp_text = resp_text.strip()
        if resp_text.startswith("```"):
            resp_text = resp_text.split("\n", 1)[1] if "\n" in resp_text else resp_text
            resp_text = resp_text.rsplit("```", 1)[0] if "```" in resp_text else resp_text
        resp_text = resp_text.strip()
        if resp_text.startswith("```json"):
            resp_text = resp_text[7:]
        data = json.loads(resp_text)
        q = data.get("question", "").strip()
        a = data.get("answer", "").strip()
        if q and a:
            return {"question": q, "answer": a, "source_question": src["question"]}
    except Exception as e:
        pass
    # fallback: 直接用原问答
    return {"question": src["question"], "answer": src["answer"], "source_question": src["question"]}

# ---- 3. 并行生成100条训练数据 ----
print("生成100条训练问答数据（并发10线程）...")
train_items = []
with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
    futures = {pool.submit(generate_one, idx): idx for idx in seed_indices[:100]}
    for i, f in enumerate(concurrent.futures.as_completed(futures), 1):
        result = f.result()
        train_items.append(result)
        if i % 20 == 0:
            print(f"  生成 {i}/100...")

# 保存
with open(f"{OUT_DIR}/train_qa.jsonl", "w", encoding="utf-8") as f:
    for item in train_items:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")
print(f"✓ 训练数据已保存: {OUT_DIR}/train_qa.jsonl ({len(train_items)}条)")

# ---- 4. 生成50条测评数据（含ground_truth用于RAGAS） ----
print("生成50条测评数据（并发10线程）...")

EVAL_PROMPT_TEMPLATE = """你是一个宝安区企业政策专家。请基于以下政策问答对，生成一个**有一定难度**的测评问题。
要求：
1. 测评问题需要一定的推理或整合能力（不是直接照抄原问题）
2. 标准答案必须严格基于政策原文
3. 格式：JSON {{"question": "...", "ground_truth": "..."}}
4. 只输出JSON

原问答对：
问题：{question}
答案：{answer}

测评数据（JSON）："""

eval_seeds = random.sample(range(len(qa_pairs)), min(70, len(qa_pairs)))

def generate_eval_one(idx):
    src = qa_pairs[idx]
    prompt = EVAL_PROMPT_TEMPLATE.format(question=src["question"], answer=src["answer"])
    try:
        resp_text = call_llm(prompt)
        resp_text = resp_text.strip()
        if resp_text.startswith("```"):
            resp_text = resp_text.split("\n", 1)[1] if "\n" in resp_text else resp_text
            resp_text = resp_text.rsplit("```", 1)[0] if "```" in resp_text else resp_text
        resp_text = resp_text.strip()
        if resp_text.startswith("```json"):
            resp_text = resp_text[7:]
        data = json.loads(resp_text)
        q = data.get("question", "").strip()
        gt = data.get("ground_truth", "").strip()
        if q and gt:
            return {"question": q, "ground_truth": gt, "source_question": src["question"]}
    except Exception as e:
        pass
    return {"question": src["question"], "ground_truth": src["answer"], "source_question": src["question"]}

eval_items = []
with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
    futures = {pool.submit(generate_eval_one, idx): idx for idx in eval_seeds[:70]}
    for i, f in enumerate(concurrent.futures.as_completed(futures), 1):
        result = f.result()
        eval_items.append(result)
        if i % 10 == 0:
            print(f"  生成 {i}/50...")

eval_items = eval_items[:50]
with open(f"{OUT_DIR}/eval_qa.jsonl", "w", encoding="utf-8") as f:
    for item in eval_items:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")
print(f"✓ 测评数据已保存: {OUT_DIR}/eval_qa.jsonl ({len(eval_items)}条)")

# ---- 5. 打印样本 ----
print("\n=== 训练数据样例 ===")
for item in train_items[:3]:
    print(f"Q: {item['question'][:80]}")
    print(f"A: {item['answer'][:120]}...\n")

print("=== 测评数据样例 ===")
for item in eval_items[:3]:
    print(f"Q: {item['question'][:80]}")
    print(f"GT: {item['ground_truth'][:120]}...\n")

print("✅ 全部数据生成完成！")
