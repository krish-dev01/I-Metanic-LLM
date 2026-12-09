# Tiny SLM (name TBD)
Small language model built from scratch: own BPE tokenizer, own GPT in plain PyTorch, random init, no pretrained models.
Assumptions: English, story-style text, public open data (TinyStories text, data only).

    pip install -r requirements.txt
    python prepare_data.py --mb 100 --vocab 4096     # download, train tokenizer, tokenize
    python train.py --preset small --steps 5000      # ~10M params; tiny=smoke test, base=~30M (GPU advised)
    python train.py --preset small --steps 10000 --resume
    python generate.py --preset small --prompt "Once upon a time"

Checkpoints in out/, loss log in out/loss_log.csv. Use --local file.txt in prepare_data.py for your own text.
Expect short simple coherent stories, not ChatGPT-style answers.

## Track B: fine-tune (not from scratch)
`finetune/qlora_kaggle.py`: QLoRA of Qwen/Qwen3.5-4B (Apache-2.0) on a Kaggle GPU. Untested until a GPU run.
## API
`api/index.py` + `vercel.json`: Vercel front with API-key auth, own model first, hosted fallback.
Privacy default: the Groq fallback is OFF per request. Send `"allow_fallback": true` only for non-sensitive prompts; `"sensitive": true` always blocks it. Never send company data to the fallback.
