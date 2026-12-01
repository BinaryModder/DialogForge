"""Из переписки получаем примеры и тензоры для PyTorch."""
import json
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset

TARGET_NAME = "Витя(основа)"


def load_samples(path):
    with open(path, encoding="utf-8") as file:
        sessions = json.load(file)

    examples = []
    for session_id, session in enumerate(sessions):
        history = []
        for message in session:
            role = "assistant" if message["author"] == TARGET_NAME else "user"
            if role == "assistant" and history:
                examples.append({
                    "session_id": session_id,
                    "context": history.copy(),
                    "answer": message["text"],
                })
            history.append({"role": role, "content": message["text"]})
    return examples


def split_examples(examples, val_ratio=0.1, seed=42):
    session_ids = sorted({example["session_id"] for example in examples})
    if len(session_ids) < 2:
        raise ValueError("Для разделения нужны хотя бы два разговора.")
    random.Random(seed).shuffle(session_ids)
    val_count = min(len(session_ids) - 1, max(1, round(len(session_ids) * val_ratio)))
    val_ids = set(session_ids[:val_count])

    train, val = [], []
    for example in examples:
        if example["session_id"] in val_ids:
            val.append(example)
        else:
            train.append(example)
    return train, val


class ChatDataset(Dataset):
    def __init__(self, examples, tokenizer, max_length=512):
        self.samples = []
        for example in examples:
            context = example["context"].copy()
            answer_ids = tokenizer.encode(
                example["answer"] + tokenizer.eos_token, add_special_tokens=False,
            )
            # Удаляем старые сообщения, пока контекст и весь ответ не поместятся.
            while context:
                prompt = tokenizer.apply_chat_template(
                    context, tokenize=False, add_generation_prompt=True,
                    enable_thinking=False,
                )
                prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
                if len(prompt_ids) + len(answer_ids) <= max_length:
                    break
                context.pop(0)
            if not context:
                continue

            input_ids = prompt_ids + answer_ids
            labels = [-100] * len(prompt_ids) + answer_ids
            attention_mask = [1] * len(input_ids)

            # Все примеры одной длины: DataLoader сможет собрать батч сам.
            padding = max_length - len(input_ids)
            input_ids += [tokenizer.pad_token_id] * padding
            labels += [-100] * padding
            attention_mask += [0] * padding
            self.samples.append({
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
                "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            })
        if not self.samples:
            raise ValueError("После ограничения длины не осталось примеров.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


if __name__ == "__main__":
    from transformers import AutoTokenizer

    root = Path(__file__).resolve().parent
    examples = load_samples(root / "data/sessions.json")
    train, val = split_examples(examples)
    print(f"Всего: {len(examples)}, обучение: {len(train)}, проверка: {len(val)}")
    tokenizer = AutoTokenizer.from_pretrained(
        "Qwen/Qwen3-1.7B", revision=(root / "model_revision.txt").read_text().strip(),
        local_files_only=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dataset = ChatDataset(train, tokenizer)
    print("После ограничения длины:", len(dataset))
    for name, tensor in dataset[0].items():
        print(name, tensor.shape, tensor.dtype)
