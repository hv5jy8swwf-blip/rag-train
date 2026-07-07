import csv
import json
import os
from typing import List

from tqdm import tqdm


def read_text_file(filepath: str) -> str:
    with open(filepath, "r", encoding="utf-8") as f:
        return f.read()


def load_csv_qa_pairs(csv_path: str) -> List[str]:
    """从CSV知识库加载问答对为文本，支持GBK编码"""
    docs = []
    # 尝试多种编码
    encodings = ["gbk", "gb2312", "utf-8", "iso-8859-1"]
    for enc in encodings:
        try:
            with open(csv_path, "r", encoding=enc) as f:
                reader = csv.DictReader(f)
                for row in reader:
                    question = row.get("question", "").strip()
                    answer = row.get("answer", "").strip()
                    if question and answer:
                        docs.append(f"[问题] {question}\n[回答] {answer}")
                print(f"  [CSV] {csv_path}: loaded with encoding {enc}, {len(docs)} QA pairs")
                return docs
        except (UnicodeDecodeError, UnicodeError):
            continue
    raise ValueError(f"Cannot decode {csv_path} with any known encoding")


def load_documents(raw_dir: str) -> List[str]:
    docs = []
    for filename in os.listdir(raw_dir):
        filepath = os.path.join(raw_dir, filename)
        if filename.endswith(".csv"):
            csv_docs = load_csv_qa_pairs(filepath)
            docs.extend(csv_docs)
            print(f"  [CSV] {filename}: {len(csv_docs)} QA pairs loaded")
        elif filename.endswith(".txt"):
            docs.append(read_text_file(filepath))
        elif filename.endswith(".md"):
            docs.append(read_text_file(filepath))
        elif filename.endswith(".jsonl"):
            with open(filepath, "r", encoding="utf-8") as f:
                for line in f:
                    data = json.loads(line)
                    docs.append(data.get("text", data.get("content", "")))
    return docs


def chunk_text(text: str, chunk_size: int = 256, overlap: int = 32) -> List[str]:
    if not text.strip():
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


class ChunkEngine:
    def __init__(self, chunk_size: int = 256, overlap: int = 32):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def process(self, documents: List[str]) -> List[str]:
        all_chunks = []
        for doc in tqdm(documents, desc="Chunking"):
            chunks = chunk_text(doc, self.chunk_size, self.overlap)
            all_chunks.extend(chunks)
        return all_chunks

    def save(self, chunks: List[str], path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(chunks, f, ensure_ascii=False, indent=2)

    @staticmethod
    def load(path: str) -> List[str]:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
