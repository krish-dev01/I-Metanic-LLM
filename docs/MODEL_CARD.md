# I Metanic LLM: model card (status: pre-release)
**Status:** no trained model is released yet. This card says what exists and what is planned, and nothing else.
## Tracks
| Track | What | Status |
|---|---|---|
| A. Scratch | Tiny GPT, own BPE tokenizer, plain PyTorch (`slm/`). Learning model. | Built; tiny preset trained 600 steps on 4 MB of stories. Produces story-like text only. |
| B. Fine-tune | QLoRA of an open base model (Qwen3.5 family, Apache-2.0; candidates 0.8B / 2B / 4B) for chat, Tamil/Tanglish/English, coding and general help. | Script written (`finetune/qlora_kaggle.py`), not yet run on GPU. |
| C. Tools | Rule-based validators (optional extra endpoint), RAG helpers. | Validators done and tested. |
## Intended use
General assistant: chat, Q&A, writing, code help, Tamil/English. Not for medical, legal or financial decisions.
## Capabilities (target, NOT yet verified)
Chat; coding (inherited from base); vision (inherited from base multimodal model); speech via separate models (not in scope of the base). No video generation.
## Data
Public, licensed text and synthetic examples only. No private or company data is used for training. Dataset list and licenses will be recorded in `docs/DATA.md` before any release.
## Limitations
Small models make mistakes, invent facts, and are weak at arithmetic; the validators handle money math deterministically.
## License
Code Apache-2.0. Weights: follow the base model license once released.
