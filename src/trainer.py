import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)
from tqdm import tqdm

from src.generator import build_rag_prompt
from src.retriever import Retriever


@dataclass
class TrainExample:
    question: str
    answer: str
    contexts: List[str]


class RAGDataset(Dataset):
    def __init__(self, examples: List[TrainExample]):
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


class RAGTrainer:
    def __init__(
        self,
        retriever: Retriever,
        model_name: str,
        device: str = "cpu",
        lr: float = 2e-5,
        num_epochs: int = 3,
        batch_size: int = 4,
        gradient_accumulation_steps: int = 2,
        warmup_steps: int = 100,
        max_length: int = 2048,
        output_dir: str = "models/rag_checkpoint",
    ):
        self.retriever = retriever
        self.device = device
        self.lr = lr
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.warmup_steps = warmup_steps
        self.max_length = max_length
        self.output_dir = output_dir

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, trust_remote_code=True, torch_dtype=torch.float32
        ).to(device)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def prepare_data(self, examples: List[TrainExample]) -> List[str]:
        texts = []
        for ex in examples:
            prompt = build_rag_prompt(ex.question, ex.contexts)
            full_text = prompt + ex.answer
            texts.append(full_text)
        return texts

    def collate_fn(self, batch: List[TrainExample]):
        texts = self.prepare_data(batch)
        encodings = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encodings["labels"] = encodings["input_ids"].clone()
        return encodings

    def train(self, train_examples: List[TrainExample], eval_examples: Optional[List[TrainExample]] = None):
        dataset = RAGDataset(train_examples)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, collate_fn=self.collate_fn)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr)
        total_steps = len(dataloader) * self.num_epochs
        scheduler = get_linear_schedule_with_warmup(optimizer, self.warmup_steps, total_steps)

        self.model.train()
        global_step = 0

        for epoch in range(self.num_epochs):
            epoch_loss = 0.0
            progress = tqdm(dataloader, desc=f"Epoch {epoch+1}/{self.num_epochs}")

            for step, batch in enumerate(progress):
                batch = {k: v.to(self.device) for k, v in batch.items()}
                outputs = self.model(**batch)
                loss = outputs.loss / self.gradient_accumulation_steps
                loss.backward()
                epoch_loss += loss.item()

                if (step + 1) % self.gradient_accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1

                progress.set_postfix(loss=loss.item() * self.gradient_accumulation_steps, lr=scheduler.get_last_lr()[0])

            avg_loss = epoch_loss * self.gradient_accumulation_steps / len(dataloader)
            print(f"Epoch {epoch+1} average loss: {avg_loss:.4f}")

            self.save_checkpoint(os.path.join(self.output_dir, f"epoch-{epoch+1}"))

        return self.model

    def save_checkpoint(self, path: str):
        os.makedirs(path, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        print(f"Checkpoint saved to {path}")

    @classmethod
    def generate_synthetic_data(cls, raw_texts: List[str], num_examples: int = 50) -> List[TrainExample]:
        import random
        examples = []
        for _ in range(num_examples):
            text = random.choice(raw_texts)
            sentences = [s.strip() for s in text.replace("。", "。\n").replace("？", "？\n").split("\n") if s.strip()]
            if len(sentences) < 2:
                continue
            idx = random.randint(0, len(sentences) - 1)
            question = sentences[idx]
            answer = sentences[min(idx + 1, len(sentences) - 1)]
            contexts = random.sample(sentences, min(3, len(sentences)))
            examples.append(TrainExample(question=question, answer=answer, contexts=contexts))
        return examples
