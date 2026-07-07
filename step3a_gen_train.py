#!/usr/bin/env python
"""
step3a_gen_train.py - 生成100条训练问答数据（分批 + 检查点）
"""
import csv, json, os, random, sys, requests, time

OLLAMA_URL = "http://localhost:11434"
LLM_MODEL = "qwen2.5:7b"
CSV_PATH = "data/raw/knowledge_base.csv"
OUT_FILE = "data/train_qa.jsonl"
CHECKPOINT = "data/.gen_train_progress.json"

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
    except (UnicodeDecodeError, UnicodeError):
        continue
print(f"知识库: {len(qa_pairs)} 条")

# 检查上次进度
done_questions = set()
if os.path.exists(OUT_FILE):
    with open(OUT_FILE, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            done_questions.add(item.get("source_question", ""))
    print(f"已有 {len(done_questions)} 条已完成")

# 选种子
random.seed(42)
all_seeds = random.sample(range(len(qa_pairs)), min(120, len(qa_pairs)))
pending = [qa_pairs[i] for i in all_seeds if qa_pairs[i]["question"] not in done_questions]
pending = pending[:100 - len(done_questions + pending)]

if len(done_questions) >= 100:
    print("✅ 100条训练数据已全部生成完毕！")
    sys.exit(0)

print(f"还需生成 {len(pending)} 条...")

PROMPT_TEMPLATE = """你是一个宝安区企业政策专家。请基于以下政策问答对，生成一个**新的不同角度**的问答对。

原问答对：
问题：{question}
答案：{answer}

要求：
1. 新问题要与原问题不同（换角度、换表述、聚焦不同细节）
2. 新答案必须严格基于政策原文，不编造
3. 格式：{{"question": "...", "answer": "..."}}
4. 只输出JSON，不要其他文字

新问答对（JSON）："""

# 逐条生成
os.makedirs("data", exist_ok=True)
f_out = open(OUT_FILE, "a", encoding="utf-8")

for i, src in enumerate(pending):
    prompt = PROMPT_TEMPLATE.format(question=src["question"], answer=src["answer"])
    try:
        resp = requests.post(f"{OLLAMA_URL}/api/generate", json={
            "model": LLM_MODEL, "prompt": prompt,
            "stream": False, "temperature": 0.8, "max_tokens": 1024,
        }, timeout=120)
        resp.raise_for_status()
        text = resp.json()["response"].strip()
        # 解析JSON
        text = text.replace("```json", "").replace("```", "").strip()
        data = json.loads(text)
        q = data.get("question", "").strip()
        a = data.get("answer", "").strip()
        if not q or not a:
            raise ValueError("空字段")
    except Exception as e:
        print(f"  [{i+1}] 生成失败，使用原文: {e}")
        q, a = src["question"], src["answer"]

    item = {"question": q, "answer": a, "source_question": src["question"]}
    f_out.write(json.dumps(item, ensure_ascii=False) + "\n")
    f_out.flush()
    print(f"  [{i+1}/{len(pending)}] 完成: {q[:40]}...")
    time.sleep(0.5)  # 避免Ollama过载

f_out.close()
total = sum(1 for _ in open(OUT_FILE, "r"))
print(f"\n✅ 训练数据已保存: {OUT_FILE} ({total}条)")
