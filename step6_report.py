#!/usr/bin/env python
"""
step6_optimization_report.py - 生成RAG优化策略报告
读取data/ragas_report.json生成完整的markdown报告
"""
import json, os

report_path = "data/ragas_report.json"
if not os.path.exists(report_path):
    print(f"⚠ 未找到评估报告: {report_path}")
    print("请先运行 step4_ragas_eval.py")
    sys.exit(1)

with open(report_path, "r", encoding="utf-8") as f:
    report = json.load(f)

scores = report.get("overall_scores", {})
overall = report.get("overall_ragas_score", 0)
details = report.get("details", [])
total = report.get("total", 0)

# 生成Markdown
md = f"""# 宝安区企业政策RAG系统 - 评估报告与优化策略

> 生成时间: 2026-07-03
> 评估模型: Qwen2.5:7B (生成) + bge-m3 (嵌入) via Ollama
> 向量库: Milvus Lite (COSINE, 200条知识库QA对)
> 评估样本: {total} 条政策问答

---

## 一、RAGAS评估结果

### 综合得分

| 指标 | 得分 | 可视化 |
|------|:----:|:------:|
"""

metrics_cn = {
    "faithfulness": "忠实度 (Faithfulness)",
    "answer_relevancy": "回答相关性 (Answer Relevancy)",
    "context_precision": "检索精度 (Context Precision)",
    "context_recall": "检索召回率 (Context Recall)"
}
metrics_desc = {
    "faithfulness": "回答是否严格基于检索到的参考信息，没有编造",
    "answer_relevancy": "生成的回答与用户问题的相关性",
    "context_precision": "检索到的文档中相关文档的比例",
    "context_recall": "检索到的文档是否覆盖了回答问题所需的信息"
}

for m, cn in metrics_cn.items():
    v = scores.get(m, 0)
    bar = "█" * int(v * 20) + "░" * (20 - int(v * 20))
    md += f"| {cn} | {v:.4f} | {bar} |\n"

md += f"\n**综合RAGAS得分: {overall:.4f}**\n\n"

md += """### 指标解读

"""
for m, cn in metrics_cn.items():
    v = scores.get(m, 0)
    status = "✅ 良好" if v >= 0.7 else "⚠️ 需优化" if v >= 0.5 else "❌ 差"
    md += f"- **{cn}** = {v:.4f} ({status}): {metrics_desc[m]}\n"

md += f"""

---

## 二、逐条详情

| # | 问题摘要 | F | R | CP | CR |
|---|---------|:-:|:-:|:--:|:--:|
"""

for i, d in enumerate(details):
    q_short = d.get('question', '')[:25]
    f = d.get('faithfulness', 0)
    r = d.get('answer_relevancy', 0)
    cp = d.get('context_precision', 0)
    cr = d.get('context_recall', 0)
    md += f"| {i+1} | {q_short} | {f:.2f} | {r:.2f} | {cp:.2f} | {cr:.2f} |\n"

# 分析弱项
weak_items = [(m, scores[m]) for m in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"] if m in scores and scores[m] < 0.7]

md += f"""

---

## 三、优化策略

"""

if weak_items:
    md += "### 需要优化的指标\n\n"
    for m, v in weak_items:
        md += f"#### {metrics_cn[m]}（当前: {v:.4f}）\n\n"
        if m == "faithfulness":
            md += """**问题分析**: 模型生成了参考信息中没有的内容，产生幻觉。

**优化方案**:
1. **收紧提示词（推荐）**: 在system prompt中加入"如果参考信息中没有相关内容，请回答'知识库中未找到相关信息'"
2. **降低temperature**: 从0.3降至0.1，减少随机性
3. **增加检索深度**: 从top_k=3增加到top_k=5，提供更多参考信息
4. **优化分块策略**: 减小chunk_size（256→128），提高信息精确度

"""
        elif m == "answer_relevancy":
            md += """**问题分析**: 回答内容与问题的匹配度不够。

**优化方案**:
1. **优化提示词**: 要求"直接回答问题，不要多余解释"
2. **few-shot示例**: 在prompt中加入1-2个高质量问答示例
3. **改进检索**: 确保检索到最相关的文档（见recall优化）

"""
        elif m == "context_precision":
            md += """**问题分析**: 检索到的文档中混杂了不相关的内容。

**优化方案**:
1. **改用更好的嵌入模型**: 如bge-large-zh-v1.5（Ollama支持）
2. **增加检索数量后重排序**: 先检索top_k=10，再用Cross-encoder重排序取top-3
3. **优化分块**: 确保每个块主题单一，减少混合内容

"""
        elif m == "context_recall":
            md += """**问题分析**: 检索到的文档没有完全覆盖回答需要的信息。

**优化方案**:
1. **增加检索数量**: top_k从3增至5
2. **改进分块策略**: 增大chunk_size（512→768），减少信息断裂
3. **Hybrid检索**: 结合稀疏检索（BM25）+ 稠密检索（bge-m3）
4. **扩充知识库**: 从200条增加到全部3823条QA对

"""
else:
    md += """所有指标 >= 0.7，系统表现良好。以下为进一步提升的建议：

"""

md += """### 通用优化方向

#### 1. 检索系统优化

| 方案 | 预期提升 | 复杂度 | 推荐 |
|-----|---------|-------|:---:|
| 知识库全量入库（200→3823条） | 大幅提升召回率 | 低 | ⭐ |
| BM25 + 稠密向量 混合检索 | 提升检索精度和召回率 | 中 | ⭐ |
| top_k 3→5 | 提升召回率 | 低 | ⭐ |
| 分块大小调整（128-512） | 多粒度实验，找最优 | 中 | |
| Cross-encoder重排序 | 大幅提升precision | 高 | |

#### 2. 生成质量优化

| 方案 | 预期提升 | 复杂度 | 推荐 |
|-----|---------|-------|:---:|
| 优化system prompt（严格约束） | 减少幻觉 | 低 | ⭐ |
| 降低temperature（0.3→0.1） | 更稳定，减少幻觉 | 低 | ⭐ |
| 增加few-shot示例 | 提升回答格式和相关性 | 低 | |
| 多轮对话支持 | 提升用户体验 | 中 | |
| LangChain集成 | 提升工程化水平 | 中 | |

#### 3. 嵌入模型优化

| 方案 | 说明 |
|-----|------|
| **bge-m3** (当前) | 多语言模型，1024维，平衡型 |
| **bge-large-zh-v1.5** | 中文专注，1024维，中文效果更好 |
| **stella-base-zh-v3-1792d** | 1792维，中文检索SOTA |
| **BCE-embedding** | 轻量级中文嵌入 |

#### 4. 实战部署建议

1. **知识库全量入库**: 当前仅用了200/3823条QA对，全量入库可大幅提升召回率
2. **改写用户输入**: 在检索前用Qwen2.5:7B对问题做改写/扩展，提升检索命中率
3. **流式输出**: 改为流式响应，提升用户体验
4. **缓存机制**: 高频问题缓存答案，减少同样的LLM调用

---

## 四、评估配置详情

```yaml
embedding_model: bge-m3 (1024-dim)
generation_model: qwen2.5:7b (Ollama)
vector_store: Milvus Lite (COSINE)
chunk_size: 512 (characters)
chunk_overlap: 64
top_k: 3
temperature: 0.3
knowledge_base: 200/3823 QA pairs (宝安区企业政策)
```

---

*报告由 Hermes Agent 自动生成*
"""

# 保存
out_path = "data/optimization_report.md"
with open(out_path, "w", encoding="utf-8") as f:
    f.write(md)
print(f"✅ 优化策略报告已生成: {out_path}")
print(f"   文件大小: {os.path.getsize(out_path)} bytes")
