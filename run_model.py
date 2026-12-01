from pathlib import Path
from peft import PeftModel
import torch
from huggingface_hub import HfApi
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-1.7B"
revision_file = Path(__file__).with_name("model_revision.txt")

if revision_file.exists():
    revision = revision_file.read_text().strip()
else:
    revision = HfApi().model_info(MODEL_ID).sha
    revision_file.write_text(revision + "\n")

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    raise RuntimeError("GPU недоступен: требуется MPS или CUDA.")

print(f"Устройство: {device}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=revision)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    revision=revision,
    dtype=torch.float16,
    use_safetensors=True,
).to(device)

adapter_path = (Path(__file__).resolve().parent / "outputs" / "qlora-vitya")

model = PeftModel.from_pretrained(model, adapter_path)
model.eval()

messages = []

while True:

    user_text = input("Ты: ").strip()
    if user_text.lower() in {"exit", "выход"}:
        break
    if not user_text:
        continue

    # Такой же формат текста, как в обучающей переписке.
    messages.append({"role": "user", "content": ">>> " + user_text})

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=False,
    ).to(device)

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=True,
            temperature=0.7,
            top_p=0.8,
            top_k=20,
            repetition_penalty=1.1,
            no_repeat_ngram_size=4,
            pad_token_id=tokenizer.eos_token_id,
        )

    tokens = output[0, inputs["input_ids"].shape[1]:]
    answer = tokenizer.decode(tokens, skip_special_tokens=True).strip()
    print("Модель:", answer)
    messages.append({"role": "assistant", "content": answer})
