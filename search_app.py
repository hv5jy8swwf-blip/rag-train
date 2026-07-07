#!/usr/bin/env python
"""
search_app.py - 通用向量数据库检索前端 (Flask)
启动: /d/Anaconda/python.exe search_app.py
访问: http://localhost:5000
"""
import json, os, sys, threading, uuid, time, queue, csv, re
import requests
from flask import Flask, render_template_string, request, jsonify, Response, stream_with_context
from pymilvus import MilvusClient

app = Flask(__name__)

# ===== 配置 =====
OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "bge-m3"
LLM_MODEL = "qwen2.5:7b"
MILVUS_DB = "http://localhost:19530"  # 独立 Milvus 服务
COLLECTION = "rag_chunks"
TOP_K = 5
DIM = 1024

# ===== 初始化 =====
client = MilvusClient(MILVUS_DB)
client.load_collection(COLLECTION)

# ===== 后台训练任务 =====
training_tasks = {}  # task_id -> {status, progress, message, queue}

def get_embedding(text, model=EMBED_MODEL):
    r = requests.post(f"{OLLAMA_URL}/api/embeddings",
        json={"model": model, "prompt": text}, timeout=180)
    return r.json()["embedding"]

def embed_batch(texts, model=EMBED_MODEL, threads=5):
    """并发嵌入一批文本"""
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as ex:
        futures = {ex.submit(get_embedding, t, model): i for i, t in enumerate(texts)}
        results = [None] * len(texts)
        for f in concurrent.futures.as_completed(futures):
            idx = futures[f]
            results[idx] = f.result()
    return results

def chunk_text(text, chunk_size=512, overlap=64):
    """按段落分块，再按字符大小合并"""
    paras = re.split(r'\n\s*\n', text.strip())
    chunks = []
    buf = ""
    for p in paras:
        p = p.strip()
        if not p:
            continue
        if len(buf) + len(p) < chunk_size:
            buf = (buf + "\n\n" + p).strip()
        else:
            if buf:
                chunks.append(buf)
            buf = p
    if buf:
        chunks.append(buf)
    # 对长块再切割
    final = []
    for c in chunks:
        if len(c) <= chunk_size:
            final.append(c)
        else:
            for i in range(0, len(c), chunk_size - overlap):
                final.append(c[i:i+chunk_size])
    return final

def process_upload(task_id, filepath, filename, q):
    """后台处理上传文件"""
    task = training_tasks[task_id]
    def emit(status, progress, msg):
        task["status"] = status
        task["progress"] = progress
        task["message"] = msg
        q.put({"status": status, "progress": progress, "message": msg})

    try:
        ext = os.path.splitext(filename)[1].lower()
        # 读取
        emit("processing", 5, "正在读取文件...")
        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            raw = f.read()
        emit("processing", 10, f"文件读取完毕 ({len(raw)} 字符)")

        # 解析 chunks
        chunks = []
        if ext == ".csv":
            lines = raw.strip().split("\n")
            for line in lines:
                parts = line.split(",")
                if len(parts) >= 2:
                    # assume Q&A format
                    if "?" in parts[0] or "？" in parts[0]:
                        chunks.append(f"问题：{parts[0]}\n回答：{','.join(parts[1:])}")
                    else:
                        chunks.append(line)
                else:
                    chunks.append(line)
        elif ext == ".json":
            data = json.loads(raw)
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, dict):
                        qq = item.get("question") or item.get("q") or item.get("Q", "")
                        aa = item.get("answer") or item.get("a") or item.get("A", "")
                        tt = item.get("text") or item.get("content", "")
                        if qq and aa:
                            chunks.append(f"问题：{qq}\n回答：{aa}")
                        elif tt:
                            chunks.append(tt)
                        else:
                            chunks.append(json.dumps(item, ensure_ascii=False))
            else:
                chunks = chunk_text(raw)
        else:  # .txt 等
            chunks = chunk_text(raw)

        # 去重
        seen = set()
        unique = []
        for c in chunks:
            c = c.strip()
            if c and c not in seen:
                seen.add(c)
                unique.append(c)
        chunks = unique
        n = len(chunks)
        emit("processing", 20, f"分块完成：{n} 条 (去重后)")

        # 重建集合（确保schema正确，旧数据清空）
        emit("processing", 15, "重建集合...")
        try:
            client.drop_collection(COLLECTION)
        except:
            pass
        from pymilvus import CollectionSchema, FieldSchema, DataType
        schema = CollectionSchema([
            FieldSchema("id", DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema("text", DataType.VARCHAR, max_length=65535),
            FieldSchema("vector", DataType.FLOAT_VECTOR, dim=DIM),
        ])
        client.create_collection(COLLECTION, schema=schema, metric_type="COSINE", enable_dynamic_field=True)

        # 分批向量化 + 入库
        batch_size = 20
        total_batches = (n + batch_size - 1) // batch_size
        inserted = 0
        for bi in range(total_batches):
            batch = chunks[bi * batch_size : (bi + 1) * batch_size]
            pct = 20 + int(50 * (bi / total_batches))
            emit("processing", pct, f"向量化中 ({bi*batch_size+1}-{min((bi+1)*batch_size, n)}/{n})...")

            vecs = embed_batch(batch)

            pct2 = 70 + int(20 * ((bi + 1) / total_batches))
            emit("processing", pct2, f"入库中 ({bi*batch_size+1}-{min((bi+1)*batch_size, n)}/{n})...")

            data = [{"text": t, "vector": v} for t, v in zip(batch, vecs)]
            client.insert(COLLECTION, data)
            inserted += len(batch)

        # 刷新统计
        stats = client.get_collection_stats(COLLECTION)
        total = stats.get("row_count", 0)
        emit("done", 100, f"✅ 完成！新增 {inserted} 条，集合共 {total} 条数据")

    except Exception as e:
        emit("error", 0, f"❌ 处理失败: {str(e)}")
    finally:
        try:
            os.remove(filepath)
        except:
            pass


# ===== 检索 API =====
@app.route("/api/search", methods=["POST"])
def api_search():
    data = request.get_json()
    query = data.get("query", "").strip()
    top_k = int(data.get("top_k", TOP_K))
    use_rag = data.get("use_rag", False)
    llm_model = data.get("llm_model", LLM_MODEL)

    if not query:
        return jsonify({"error": "请输入查询内容"})

    try:
        vec = get_embedding(query)
        hits = client.search(COLLECTION, [vec], limit=top_k,
            output_fields=["text"], metric_type="COSINE")[0]

        results = []
        for h in hits:
            results.append({
                "id": h["id"],
                "text": h["entity"]["text"],
                "score": round(h["distance"], 4),
            })

        answer = None
        if use_rag and results:
            context = "\n\n".join([f"[{i+1}] {r['text']}" for i, r in enumerate(results)])
            prompt = f"""根据以下参考信息回答问题。

参考信息：
{context}

问题：{query}

请基于参考信息回答，如果参考信息中没有相关内容则说"未找到相关信息"。回答简洁清晰。

回答："""
            r = requests.post(f"{OLLAMA_URL}/api/generate", json={
                "model": llm_model, "prompt": prompt,
                "stream": False, "temperature": 0.3, "max_tokens": 1024,
            }, timeout=300)
            answer = r.json()["response"]

        return jsonify({
            "query": query,
            "top_k": top_k,
            "collection": COLLECTION,
            "results": results,
            "answer": answer,
        })
    except Exception as e:
        return jsonify({"error": str(e)})

# ===== 训练 API =====
@app.route("/api/upload", methods=["POST"])
def api_upload():
    if "file" not in request.files:
        return jsonify({"error": "请选择文件"}), 400
    f = request.files["file"]
    if f.filename == "":
        return jsonify({"error": "文件名为空"}), 400

    task_id = uuid.uuid4().hex[:12]
    tmpdir = "data/uploads"
    os.makedirs(tmpdir, exist_ok=True)
    filepath = os.path.join(tmpdir, f"{task_id}_{f.filename}")
    f.save(filepath)

    q = queue.Queue()
    training_tasks[task_id] = {
        "status": "queued",
        "progress": 0,
        "message": "排队中...",
        "queue": q,
    }

    t = threading.Thread(target=process_upload, args=(task_id, filepath, f.filename, q), daemon=True)
    t.start()

    return jsonify({
        "task_id": task_id,
        "filename": f.filename,
        "status": "queued",
    })

@app.route("/api/progress/<task_id>")
def api_progress(task_id):
    """SSE 实时进度流"""
    task = training_tasks.get(task_id)
    if not task:
        return jsonify({"error": "task not found"}), 404

    def gen():
        q = task["queue"]
        while True:
            try:
                msg = q.get(timeout=2)
                yield f"data: {json.dumps(msg, ensure_ascii=False)}\n\n"
                if msg.get("status") in ("done", "error"):
                    break
            except queue.Empty:
                yield f"data: {json.dumps({'status': task['status'], 'progress': task['progress'], 'message': task['message']}, ensure_ascii=False)}\n\n"
                if task["status"] in ("done", "error"):
                    break

    return Response(stream_with_context(gen()), mimetype="text/event-stream")

@app.route("/api/tasks")
def api_tasks():
    """返回所有任务状态"""
    items = []
    for tid, t in training_tasks.items():
        items.append({
            "task_id": tid,
            "status": t["status"],
            "progress": t["progress"],
            "message": t["message"],
        })
    # 清理已完成/出错的
    for tid in list(training_tasks.keys()):
        if training_tasks[tid]["status"] in ("done", "error"):
            del training_tasks[tid]
    return jsonify({"tasks": items})

# ===== 主页面 =====
INDEX_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Vector DB 检索系统</title>
<style>
* { margin: 0; padding: 0; box-sizing: border-box; }
body {
  font-family: -apple-system, 'Microsoft YaHei', sans-serif;
  background: #f5f5f5; min-height: 100vh; color: #333;
}
.header {
  background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
  color: white; padding: 24px 0; text-align: center;
  box-shadow: 0 4px 20px rgba(0,0,0,0.2);
}
.header h1 { font-size: 24px; font-weight: 600; letter-spacing: 2px; }
.header p { font-size: 13px; opacity: 0.7; margin-top: 6px; }
.container { max-width: 1200px; margin: 0 auto; padding: 24px 20px; }

/* 标签页 */
.tabs { display: flex; gap: 0; margin-bottom: 0; }
.tab-btn {
  padding: 12px 28px; border: none; background: #e5e7eb;
  color: #666; font-size: 14px; cursor: pointer;
  border-radius: 10px 10px 0 0; transition: all 0.2s;
  font-weight: 500;
}
.tab-btn.active { background: white; color: #1a1a2e; box-shadow: 0 -2px 8px rgba(0,0,0,0.05); }
.tab-btn:hover:not(.active) { background: #d1d5db; }
.tab-content { display: none; }
.tab-content.active { display: block; }

/* 检索面板 */
.search-box {
  background: white; border-radius: 0 12px 12px 12px; padding: 24px;
  box-shadow: 0 2px 12px rgba(0,0,0,0.06); margin-bottom: 24px;
}
.search-row { display: flex; gap: 12px; align-items: center; }
.search-row input {
  flex: 1; padding: 14px 20px; border: 2px solid #e5e7eb;
  border-radius: 8px; font-size: 15px; outline: none;
  transition: border-color 0.2s;
}
.search-row input:focus { border-color: #2563eb; }
.search-row button {
  background: #2563eb; color: white; border: none;
  padding: 14px 28px; border-radius: 8px; font-size: 15px;
  cursor: pointer; font-weight: 500; transition: all 0.2s;
  white-space: nowrap;
}
.search-row button:hover { background: #1d4ed8; }
.search-row button:disabled { opacity: 0.5; cursor: not-allowed; }
.options-row { display: flex; gap: 20px; margin-top: 14px; align-items: center; flex-wrap: wrap; }
.options-row label { font-size: 14px; color: #666; cursor: pointer; display: flex; align-items: center; gap: 6px; }
.options-row input[type="checkbox"] { width: 16px; height: 16px; cursor: pointer; }
.options-row input[type="number"] {
  width: 60px; padding: 4px 8px; border: 1px solid #d1d5db;
  border-radius: 6px; font-size: 13px; text-align: center;
}
select { font-size: 12px; padding: 3px 6px; border: 1px solid #d1d5db; border-radius: 4px; }
.results { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
@media (max-width: 768px) { .results { grid-template-columns: 1fr; } }
.panel {
  background: white; border-radius: 12px; padding: 20px;
  box-shadow: 0 2px 12px rgba(0,0,0,0.06);
}
.panel h3 { font-size: 15px; color: #1a1a2e; margin-bottom: 16px; padding-bottom: 10px; border-bottom: 2px solid #e5e7eb; }
.panel h3 span { font-size: 12px; color: #999; font-weight: normal; margin-left: 8px; }
.result-card {
  padding: 14px; border: 1px solid #e5e7eb; border-radius: 8px;
  margin-bottom: 10px; transition: all 0.2s;
}
.result-card:hover { border-color: #2563eb; box-shadow: 0 2px 8px rgba(37,99,235,0.08); }
.result-card .meta { display: flex; justify-content: space-between; margin-bottom: 6px; font-size: 12px; }
.result-card .id { color: #2563eb; font-weight: 500; }
.result-card .score { color: #6b7280; }
.score-bar { height: 3px; background: #e5e7eb; border-radius: 2px; margin-bottom: 8px; overflow: hidden; }
.score-bar .fill { height: 100%; background: linear-gradient(90deg, #3b82f6, #2563eb); border-radius: 2px; transition: width 0.5s; }
.result-card .text { font-size: 13px; line-height: 1.6; color: #555; max-height: 120px; overflow: hidden; }
.result-card .text.expanded { max-height: none; }
.result-card .toggle-btn {
  font-size: 12px; color: #2563eb; cursor: pointer; margin-top: 4px; display: inline-block;
}
.answer-box { font-size: 14px; line-height: 1.8; color: #333; white-space: pre-wrap; }
.answer-box .empty { color: #999; font-style: italic; text-align: center; padding: 40px 0; }
.loading { text-align: center; padding: 40px 0; color: #666; }
.loading .spinner {
  width: 32px; height: 32px; border: 3px solid #e5e7eb; border-top-color: #2563eb;
  border-radius: 50%; animation: spin 0.8s linear infinite; margin: 0 auto 12px;
}
@keyframes spin { to { transform: rotate(360deg); } }
.error { color: #dc2626; padding: 20px; text-align: center; background: #fef2f2; border-radius: 8px; }
.stats { font-size: 12px; color: #999; margin-top: 12px; text-align: right; }

/* 训练面板 */
.train-box {
  background: white; border-radius: 0 12px 12px 12px; padding: 24px;
  box-shadow: 0 2px 12px rgba(0,0,0,0.06);
}
.train-upload {
  border: 2px dashed #d1d5db; border-radius: 12px;
  padding: 40px; text-align: center; cursor: pointer;
  transition: all 0.2s; margin-bottom: 20px;
}
.train-upload:hover { border-color: #2563eb; background: #f8faff; }
.train-upload.dragover { border-color: #2563eb; background: #eff6ff; }
.train-upload .icon { font-size: 48px; margin-bottom: 12px; }
.train-upload p { color: #666; font-size: 14px; }
.train-upload .hint { font-size: 12px; color: #999; margin-top: 6px; }
.file-info {
  display: flex; align-items: center; gap: 12px;
  padding: 12px 16px; background: #f9fafb; border-radius: 8px;
  margin-bottom: 16px;
}
.file-info .name { flex: 1; font-size: 14px; color: #333; }
.file-info .size { font-size: 12px; color: #999; }
.file-info .remove { cursor: pointer; color: #dc2626; font-size: 18px; line-height: 1; }
.train-btn {
  background: #059669; color: white; border: none;
  padding: 12px 32px; border-radius: 8px; font-size: 15px;
  cursor: pointer; font-weight: 500; transition: all 0.2s;
}
.train-btn:hover { background: #047857; }
.train-btn:disabled { opacity: 0.5; cursor: not-allowed; }
.progress-section { margin-top: 20px; display: none; }
.progress-section.visible { display: block; }
.progress-bar-track {
  width: 100%; height: 10px; background: #e5e7eb;
  border-radius: 5px; overflow: hidden; margin-bottom: 8px;
}
.progress-bar-fill {
  height: 100%; background: linear-gradient(90deg, #059669, #10b981);
  border-radius: 5px; transition: width 0.3s; width: 0%;
}
.progress-label { font-size: 13px; color: #666; text-align: center; }
.progress-msg { font-size: 13px; color: #4b5563; margin-top: 4px; text-align: center; }

/* 支持文件类型标签 */
.format-tags { margin-top: 16px; }
.format-tags span {
  display: inline-block; padding: 3px 10px; background: #e5e7eb;
  border-radius: 4px; font-size: 11px; color: #666; margin: 2px;
}
</style>
</head>
<body>
<div class="header">
  <h1>🔍 Vector DB 检索系统</h1>
  <p>Milvus · {{ embed_model }} · {{ total_docs }} 条数据</p>
</div>
<div class="container">

  <div class="tabs">
    <button class="tab-btn active" onclick="switchTab('search')">🔍 检索</button>
    <button class="tab-btn" onclick="switchTab('train')">📚 训练</button>
  </div>

  <!-- 检索标签页 -->
  <div id="tab-search" class="tab-content active">
    <div class="search-box">
      <div class="search-row">
        <input type="text" id="query" placeholder="输入搜索内容..." onkeydown="if(event.key==='Enter') search()">
        <button id="searchBtn" onclick="search()">🔍 检索</button>
      </div>
      <div class="options-row">
        <label style="color:#999;font-size:12px">集合: {{ collection }}</label>
        <label><input type="checkbox" id="useRag" checked> 启用 LLM 生成</label>
        <label>top-k <input type="number" id="topK" value="5" min="1" max="20"></label>
        <label>LLM <select id="llmModel">
          <option value="qwen2.5:7b" selected>qwen2.5:7b</option>
          <option value="qwen2.5:0.5b">qwen2.5:0.5b</option>
        </select></label>
      </div>
    </div>
    <div class="results" id="results">
      <div class="panel" id="retrievalPanel">
        <h3>📄 检索结果 <span id="retrievalCount"></span></h3>
        <div id="retrievalContent"><div class="empty" style="text-align:center;padding:40px 0;color:#999">输入内容开始检索</div></div>
      </div>
      <div class="panel" id="answerPanel">
        <h3>🤖 LLM 回答 <span id="answerStatus"></span></h3>
        <div id="answerContent"><div class="empty" style="text-align:center;padding:40px 0;color:#999">检索后将自动生成回答</div></div>
      </div>
    </div>
    <div class="stats" id="stats"></div>
  </div>

  <!-- 训练标签页 -->
  <div id="tab-train" class="tab-content">
    <div class="train-box">
      <div class="train-upload" id="dropZone" onclick="document.getElementById('fileInput').click()">
        <div class="icon">📂</div>
        <p>点击选择文件或拖拽到此处</p>
        <p class="hint">支持 .txt .csv .json 格式</p>
        <input type="file" id="fileInput" accept=".txt,.csv,.json" style="display:none" onchange="onFileSelect(this)">
      </div>
      <div id="fileInfo" class="file-info" style="display:none">
        <span class="name" id="fileName"></span>
        <span class="size" id="fileSize"></span>
        <span class="remove" onclick="clearFile()">✕</span>
      </div>
      <button class="train-btn" id="trainBtn" disabled onclick="startTrain()">⚡ 开始训练</button>
      <div class="format-tags">
        <span>.txt</span><span>.csv</span><span>.json</span>
      </div>
      <div class="progress-section" id="progressSection">
        <div class="progress-bar-track">
          <div class="progress-bar-fill" id="progressFill"></div>
        </div>
        <div class="progress-label" id="progressLabel">0%</div>
        <div class="progress-msg" id="progressMsg">准备中...</div>
      </div>
    </div>
  </div>

</div>

<script>
let selectedFile = null;
let currentTaskId = null;

// 标签页切换
function switchTab(tab) {
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
  if (tab === 'search') {
    document.querySelectorAll('.tab-btn')[0].classList.add('active');
    document.getElementById('tab-search').classList.add('active');
  } else {
    document.querySelectorAll('.tab-btn')[1].classList.add('active');
    document.getElementById('tab-train').classList.add('active');
  }
}

// 拖拽支持
const dropZone = document.getElementById('dropZone');
dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.classList.add('dragover'); });
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
dropZone.addEventListener('drop', e => {
  e.preventDefault();
  dropZone.classList.remove('dragover');
  if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
});

function onFileSelect(input) {
  if (input.files.length) handleFile(input.files[0]);
}

function handleFile(file) {
  const ext = file.name.split('.').pop().toLowerCase();
  if (!['txt','csv','json'].includes(ext)) {
    alert('仅支持 .txt .csv .json 格式');
    return;
  }
  selectedFile = file;
  document.getElementById('fileName').textContent = file.name;
  document.getElementById('fileSize').textContent = (file.size / 1024).toFixed(1) + ' KB';
  document.getElementById('fileInfo').style.display = 'flex';
  document.getElementById('trainBtn').disabled = false;
  document.getElementById('dropZone').style.display = 'none';
}

function clearFile() {
  selectedFile = null;
  document.getElementById('fileInfo').style.display = 'none';
  document.getElementById('trainBtn').disabled = true;
  document.getElementById('dropZone').style.display = 'block';
}

function startTrain() {
  if (!selectedFile) return;
  const btn = document.getElementById('trainBtn');
  btn.disabled = true; btn.textContent = '⏳ 训练中...';

  const ps = document.getElementById('progressSection');
  ps.classList.add('visible');
  setProgress(2, '上传文件中...');

  const form = new FormData();
  form.append('file', selectedFile);

  fetch('/api/upload', { method: 'POST', body: form })
    .then(r => r.json())
    .then(data => {
      if (data.error) { setProgress(0, '❌ ' + data.error); btn.disabled = false; btn.textContent = '⚡ 开始训练'; return; }
      currentTaskId = data.task_id;
      setProgress(5, '排队中，等待处理...');
      // 连接 SSE
      const evt = new EventSource('/api/progress/' + data.task_id);
      evt.onmessage = e => {
        const msg = JSON.parse(e.data);
        setProgress(msg.progress, msg.message);
        if (msg.status === 'done') {
          evt.close();
          btn.textContent = '✅ 完成';
          updateDocCount();
        } else if (msg.status === 'error') {
          evt.close();
          btn.textContent = '🔄 重试';
          btn.disabled = false;
        }
      };
      evt.onerror = () => {
        // 尝试轮询
        evt.close();
        const poll = setInterval(() => {
          fetch('/api/tasks').then(r => r.json()).then(td => {
            const task = td.tasks.find(t => t.task_id === data.task_id);
            if (task) {
              setProgress(task.progress, task.message);
              if (task.status === 'done' || task.status === 'error') {
                clearInterval(poll);
                btn.textContent = task.status === 'done' ? '✅ 完成' : '🔄 重试';
                btn.disabled = task.status !== 'error';
                if (task.status === 'done') updateDocCount();
              }
            } else {
              clearInterval(poll);
            }
          });
        }, 2000);
      };
    })
    .catch(err => {
      setProgress(0, '❌ 请求失败: ' + err.message);
      btn.disabled = false; btn.textContent = '⚡ 开始训练';
    });
}

function setProgress(pct, msg) {
  document.getElementById('progressFill').style.width = pct + '%';
  document.getElementById('progressLabel').textContent = Math.round(pct) + '%';
  document.getElementById('progressMsg').textContent = msg;
}

// 检索功能
function search() {
  if (window._loading) return;
  const query = document.getElementById('query').value.trim();
  if (!query) { document.getElementById('query').focus(); return; }

  window._loading = true;
  const btn = document.getElementById('searchBtn');
  btn.disabled = true; btn.textContent = '⏳ 检索中...';

  document.getElementById('retrievalContent').innerHTML = '<div class="loading"><div class="spinner"></div>正在检索向量库...</div>';
  document.getElementById('retrievalCount').textContent = '';
  document.getElementById('answerContent').innerHTML = '<div class="loading"><div class="spinner"></div>正在生成回答...</div>';
  document.getElementById('answerStatus').textContent = '';
  document.getElementById('stats').textContent = '';

  fetch('/api/search', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      query: query,
      top_k: parseInt(document.getElementById('topK').value),
      use_rag: document.getElementById('useRag').checked,
      llm_model: document.getElementById('llmModel').value,
    })
  })
  .then(r => r.json())
  .then(data => {
    if (data.error) {
      document.getElementById('retrievalContent').innerHTML = '<div class="error">❌ ' + data.error + '</div>';
      document.getElementById('answerContent').innerHTML = '<div class="empty">检索出错</div>';
      return;
    }
    const res = data.results || [];
    const rc = document.getElementById('retrievalContent');
    document.getElementById('retrievalCount').textContent = '(' + res.length + '条)';

    if (res.length === 0) {
      rc.innerHTML = '<div class="empty">未找到相关内容</div>';
    } else {
      rc.innerHTML = res.map((r, i) => {
        const pct = Math.round(r.score * 100);
        return '<div class="result-card">'
          + '<div class="meta"><span class="id">#' + r.id + '</span><span class="score">余弦相似度: ' + pct + '%</span></div>'
          + '<div class="score-bar"><div class="fill" style="width:' + pct + '%"></div></div>'
          + '<div class="text" id="text-' + i + '">' + escapeHtml(r.text) + '</div>'
          + '<span class="toggle-btn" onclick="toggleText(' + i + ')">展开全文</span>'
          + '</div>';
      }).join('');
    }
    if (data.answer) {
      document.getElementById('answerContent').innerHTML = '<div class="answer-box">' + escapeHtml(data.answer).replace(/\\n/g, '<br>') + '</div>';
      document.getElementById('answerStatus').textContent = '(已生成)';
    } else if (document.getElementById('useRag').checked) {
      document.getElementById('answerContent').innerHTML = '<div class="empty">未生成回答</div>';
      document.getElementById('answerStatus').textContent = '(未生成)';
    } else {
      document.getElementById('answerContent').innerHTML = '<div class="empty">LLM 回答已关闭</div>';
      document.getElementById('answerStatus').textContent = '(已关闭)';
    }
    document.getElementById('stats').textContent = '查询: "' + data.query + '" | 集合: ' + (data.collection || '?') + ' | top-k: ' + data.top_k + ' | 匹配: ' + res.length + '条';
  })
  .catch(err => {
    document.getElementById('retrievalContent').innerHTML = '<div class="error">❌ 请求失败: ' + err.message + '</div>';
    document.getElementById('answerContent').innerHTML = '<div class="error">❌ 请求失败</div>';
  })
  .finally(() => {
    window._loading = false;
    btn.disabled = false; btn.textContent = '🔍 检索';
  });
}

function toggleText(idx) {
  const el = document.getElementById('text-' + idx);
  const btn = el.nextElementSibling;
  if (el.classList.toggle('expanded')) {
    btn.textContent = '收起';
  } else {
    btn.textContent = '展开全文';
  }
}

function escapeHtml(text) {
  const div = document.createElement('div');
  div.textContent = text;
  return div.innerHTML;
}

function updateDocCount() {
  fetch('/').then(r => r.text()).then(() => location.reload());
}
</script>
</body>
</html>"""

@app.route("/")
def index():
    stats = client.get_collection_stats(COLLECTION)
    total = stats.get("row_count", 0)
    return render_template_string(INDEX_HTML, total_docs=total, embed_model=EMBED_MODEL, collection=COLLECTION)

if __name__ == "__main__":
    print(f"🚀 启动检索前端...")
    print(f"   向量库: {MILVUS_DB}")
    print(f"   集合: {COLLECTION}")
    print(f"   嵌入: {EMBED_MODEL}")
    print(f"   生成: {LLM_MODEL}")
    print(f"   访问: http://localhost:5000")
    print(f"   按 Ctrl+C 停止")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
