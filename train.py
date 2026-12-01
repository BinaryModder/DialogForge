"""Обучение QLoRA: данные → модель → ошибка → обновление адаптера."""
import json
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from dataset import ChatDataset, load_samples, split_examples

ROOT = Path(__file__).resolve().parent
MODEL_ID = "Qwen/Qwen3-1.7B"
OUTPUT = ROOT / "outputs/qlora"  # Для нового запуска укажи новую папку.
EPOCHS = 1
MAX_LENGTH = 512
ACCUMULATION = 4  # Обновляем веса после четырёх примеров, как раньше.
LEARNING_RATE = 0.0001
DEVICE = "mps"


def load_model(revision):
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=revision, local_files_only=True,
        dtype=torch.bfloat16, device_map={"": DEVICE},
        attn_implementation="sdpa", use_safetensors=True,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        ),
    )
    model.config.use_cache = False
    # Замораживаем Qwen. Checkpointing сохраняем для экономии памяти
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    return get_peft_model(model, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05,
        target_modules="all-linear", bias="none", task_type="CAUSAL_LM",
    ))


def evaluate(model, loader):
    model.eval()
    total_loss, total_tokens = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            batch = {name: tensor.to(DEVICE) for name, tensor in batch.items()}
            count = (batch["labels"][:, 1:] != -100).sum().item()
            loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise RuntimeError(
                    "Ошибка модели стала NaN или бесконечностью.")
            total_loss += loss.item() * count
            total_tokens += count
    return total_loss / total_tokens


def train_epoch(model, loader, optimizer, epoch, step):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss, total_tokens = 0.0, 0
    metrics = []
    for index, batch in enumerate(loader):
        batch = {name: tensor.to(DEVICE) for name, tensor in batch.items()}
        count = (batch["labels"][:, 1:] != -100).sum().item()
        loss = model(**batch).loss
        if not torch.isfinite(loss):
            raise RuntimeError("Ошибка модели стала NaN или бесконечностью.")
        # Накапливаем градиенты суммы ошибок токенов.
        (loss * count).backward()
        total_loss += loss.item() * count
        total_tokens += count
        if (index + 1) % ACCUMULATION != 0 and index + 1 != len(loader):
            continue

        # Средний градиент на токен, затем одно обновление адаптера.
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.grad.div_(total_tokens)
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        average_loss = total_loss / total_tokens
        print(
            f"epoch={epoch} step={step} train_loss={average_loss:.4f}", flush=True)
        metrics.append({"epoch": epoch, "step": step,
                       "train_loss": average_loss})
        total_loss, total_tokens = 0.0, 0
    return step, metrics


def main():
    if OUTPUT.exists():
        raise FileExistsError(
            f"{OUTPUT} уже существует. Измени OUTPUT для нового запуска.")
    if not torch.backends.mps.is_available():
        raise RuntimeError("GPU MPS недоступен.")
    torch.manual_seed(42)
    revision = (ROOT / "model_revision.txt").read_text().strip()
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID, revision=revision, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    examples = load_samples(ROOT / "data/sessions.json")
    train, val = split_examples(examples)
    train_dataset = ChatDataset(train, tokenizer, MAX_LENGTH)
    val_dataset = ChatDataset(val, tokenizer, MAX_LENGTH)
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True,
                              generator=torch.Generator().manual_seed(42))
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
    print(
        f"Обучение: {len(train_dataset)}, проверка: {len(val_dataset)}", flush=True)

    model = load_model(revision)
    model.print_trainable_parameters()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LEARNING_RATE, weight_decay=0.01,
    )
    validation_loss = evaluate(model, val_loader)
    print(f"Validation до обучения: {validation_loss:.4f}", flush=True)
    metrics = [{"step": 0, "validation_loss": validation_loss}]
    step = 0
    for epoch in range(1, EPOCHS + 1):
        step, training_metrics = train_epoch(
            model, train_loader, optimizer, epoch, step)
        metrics.extend(training_metrics)
        validation_loss = evaluate(model, val_loader)
        print(
            f"Validation после эпохи {epoch}: {validation_loss:.4f}", flush=True)
        metrics.append({"epoch": epoch, "step": step,
                       "validation_loss": validation_loss})

    OUTPUT.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(OUTPUT)
    tokenizer.save_pretrained(OUTPUT)
    config = {
        "model_id": MODEL_ID, "revision": revision, "seed": 42,
        "epochs": EPOCHS, "max_length": MAX_LENGTH, "accumulation": ACCUMULATION,
        "learning_rate": LEARNING_RATE, "steps_completed": step,
        "train_examples": len(train_dataset), "validation_examples": len(val_dataset),
        "train_session_ids": sorted({x["session_id"] for x in train}),
        "validation_session_ids": sorted({x["session_id"] for x in val}),
    }
    (OUTPUT / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (OUTPUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Адаптер сохранён: {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
