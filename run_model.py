from pathlib import Path
from peft import PeftModel
import torch
from huggingface_hub import HfApi
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL_ID = "Qwen/Qwen3-4B"
revision_file = Path(__file__).with_name("model_revision.txt")

if revision_file.exists():
    revision = revision_file.read_text().strip()
else:
    revision = HfApi().model_info(MODEL_ID).sha
    revision_file.write_text(revision + "\n")

quantization_config = None
dtype = torch.float16
if torch.cuda.is_available():
    device = "cuda"
    if torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=dtype,
        bnb_4bit_use_double_quant=True,
    )
elif torch.backends.mps.is_available():
    device = "mps"
else:
    raise RuntimeError("GPU недоступен: требуется MPS или CUDA.")

print(f"Устройство: {device}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=revision)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    revision=revision,
    dtype=dtype,
    device_map={"": device},
    quantization_config=quantization_config,
    use_safetensors=True,
)

adapter_path = Path(__file__).resolve().parent / "outputs" / "qlora"
if adapter_path.exists():
    model = PeftModel.from_pretrained(model, adapter_path)
else:
    print(f"Адаптер {adapter_path} не найден. Запущена базовая модель.")
model.eval()


while True:

    user_text = input("Ты: ").strip()
    if user_text.lower() in {"exit", "выход"}:
        break
    if not user_text:
        continue

    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_text}],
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
