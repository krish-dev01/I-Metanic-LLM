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

BASE = os.environ.get("BASE", "Qwen/Qwen3.5-2B")
N_EX = int(os.environ.get("N_EX", 500))
MAX_STEPS = int(os.environ.get("MAX_STEPS", 600))
OUT = "imetanic-lora"
SYS = "You are I Metanic LLM. Answer in the user's language (English, Arabic, Tamil or Tanglish)."

tok = AutoTokenizer.from_pretrained(BASE)
_q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
try:
    model = AutoModelForCausalLM.from_pretrained(BASE, device_map={"": 0}, torch_dtype=torch.float16, quantization_config=_q)
except Exception as e:
    print("CausalLM load failed, trying ImageTextToText:", str(e)[:200])
    from transformers import AutoModelForImageTextToText
    model = AutoModelForImageTextToText.from_pretrained(BASE, device_map={"": 0}, torch_dtype=torch.float16, quantization_config=_q)

def own():
    p = "data/own_examples.jsonl"          # {"messages":[{"role":"user",...},{"role":"assistant",...}]}
    return Dataset.from_list([json.loads(l) for l in open(p, encoding="utf-8")]) if os.path.exists(p) else None

# Public open sets (CHECK each license before release). Tamil + English instruction data:
parts = []
for name, n in [("yahma/alpaca-cleaned", N_EX), ("2A2I/Arabic-OpenHermes-2.5", N_EX), ("abhinand/tamil-alpaca", N_EX // 2)]:
    try:
        if "Arabic" in name:
            d = load_dataset(name, data_files="data/train-00000-of-00008-2bc3ef7ae6d81b49.parquet", split="train").shuffle(seed=1).select(range(n))
            d = d.filter(lambda r: bool(r.get("user")) and bool(r.get("gpt")) and len(r["gpt"]) < 2500)
            def conv(r):
                return {"messages": [{"role": "system", "content": SYS}, {"role": "user", "content": r["user"]}, {"role": "assistant", "content": r["gpt"]}]}
            parts.append(d.map(conv, remove_columns=d.column_names)); continue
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
                learning_rate=2e-4, lr_scheduler_type="cosine", warmup_steps=2, logging_steps=10, save_steps=200,
                fp16=True, gradient_checkpointing=True, max_length=1024, report_to="none")
trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok,
           peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM", target_modules="all-linear"))
trainer.train()
model.save_pretrained(OUT); tok.save_pretrained(OUT)
print("LOSS_HISTORY", [(h["step"], round(h["loss"], 3)) for h in trainer.state.log_history if "loss" in h])
model.eval()
for q in ["Explain what a language model is in two sentences.", "Write a Python function that reverses a string.", "Tamil la oru chinna vanakkam sollu (reply in Tanglish).", "What is 17 * 23?", "اشرح لي ما هو نموذج اللغة في جملتين.", "اكتب دالة بايثون لعكس نص."]:
    ids = tok.apply_chat_template([{"role": "system", "content": SYS}, {"role": "user", "content": q}], add_generation_prompt=True, return_tensors="pt", return_dict=True).to(model.device)
    with torch.no_grad(): out = model.generate(**ids, max_new_tokens=120, do_sample=False)
    print("Q:", q, "\nA:", tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True), "\n---")
print("saved LoRA adapter to", OUT, "- merge + quantize to GGUF (llama.cpp) for serving")
