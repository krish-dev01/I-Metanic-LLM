"""QLoRA fine-tune of Qwen/Qwen3.5-4B (Apache-2.0) into "I Metanic LLM" on a free Kaggle GPU.
NOTE: this is a FINE-TUNE of Qwen3.5-4B, not from scratch. Keep the Qwen license with any released weights.
Run in a Kaggle notebook (GPU T4, internet on):  !pip -q install -U transformers peft trl bitsandbytes datasets accelerate
Data: only open, license-checked datasets and our own examples (data/own_examples.jsonl, chat format). No company or private data.
UNTESTED on GPU (no GPU was available when written): run a 20-step smoke test first (MAX_STEPS=20).
"""
import os, json, torch
from datasets import load_dataset, concatenate_datasets, Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig

BASE = "Qwen/Qwen3.5-4B"
MAX_STEPS = int(os.environ.get("MAX_STEPS", 600))
OUT = "imetanic-lora"
SYS = "You are I Metanic LLM. Answer in the user's language (English, Tamil or Tanglish)."

tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(
    BASE, device_map="auto", torch_dtype=torch.float16,
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                           bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True))

def own():
    p = "data/own_examples.jsonl"          # {"messages":[{"role":"user",...},{"role":"assistant",...}]}
    return Dataset.from_list([json.loads(l) for l in open(p, encoding="utf-8")]) if os.path.exists(p) else None

# Public open sets (CHECK each license before release). Tamil + English instruction data:
parts = []
for name, n in [("yahma/alpaca-cleaned", 3000), ("abhinand/tamil-alpaca", 3000)]:
    try:
        d = load_dataset(name, split="train").shuffle(seed=1).select(range(n))
        def conv(r):
            u = (r.get("instruction", "") + ("\n" + r["input"] if r.get("input") else "")).strip()
            return {"messages": [{"role": "system", "content": SYS}, {"role": "user", "content": u}, {"role": "assistant", "content": r.get("output", "")}]}
        parts.append(d.map(conv, remove_columns=d.column_names))
    except Exception as e:
        print("skip", name, e)
o = own()
if o is not None: parts.append(o)
ds = concatenate_datasets(parts).shuffle(seed=2)

cfg = SFTConfig(output_dir=OUT, max_steps=MAX_STEPS, per_device_train_batch_size=1, gradient_accumulation_steps=16,
                learning_rate=2e-4, lr_scheduler_type="cosine", warmup_ratio=0.03, logging_steps=10, save_steps=200,
                fp16=True, gradient_checkpointing=True, max_length=1024, report_to="none")
SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok,
           peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM", target_modules="all-linear")).train()
trainer_dir = OUT; model.save_pretrained(OUT); tok.save_pretrained(OUT)
print("saved LoRA adapter to", OUT, "- merge + quantize to GGUF (llama.cpp) for serving")
