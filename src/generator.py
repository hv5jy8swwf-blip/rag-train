from typing import List, Optional

import requests
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class Generator:
    def __init__(
        self,
        model_name: str = "Qwen/Qwen2-0.5B-Instruct",
        device: str = "cpu",
        max_new_tokens: int = 256,
        temperature: float = 0.7,
    ):
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=torch.float32,
        ).to(device)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def generate(self, prompt: str) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(self.device)
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            do_sample=self.temperature > 0,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        return self.tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


class OllamaGenerator:
    def __init__(self, model: str = "qwen2:0.5b", base_url: str = "http://localhost:11434"):
        self.model = model
        self.base_url = base_url.rstrip("/")

    def generate(self, prompt: str) -> str:
        resp = requests.post(
            f"{self.base_url}/api/generate",
            json={"model": self.model, "prompt": prompt, "stream": False},
            timeout=120,
        )
        return resp.json()["response"]


def build_rag_prompt(query: str, contexts: List[str]) -> str:
    context_str = "\n\n".join([f"[{i+1}] {c}" for i, c in enumerate(contexts)])
    prompt = f"""你是一个专业的宝安区政府政策问答助手。请严格根据以下参考信息回答问题。

参考信息：
{context_str}

问题：{query}

回答要求：
1. 严格基于参考信息回答，不要编造不存在的信息
2. 如果参考信息中没有相关内容，请如实说"知识库暂无相关信息"
3. 回答要简洁清晰，分点说明
4. 涉及金额、比例、条件等关键数据要准确

回答："""
    return prompt
