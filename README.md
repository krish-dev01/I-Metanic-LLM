# I Metanic LLM
A general-purpose, open-source-style language model project with an OpenAI-style API. Pre-release: see docs/MODEL_CARD.md for exactly what exists.

    api/         Vercel API front (auth, OpenAI-style routes, privacy flags, validators tool)
    slm/         scratch GPT + tokenizer (learning track);  prepare_data.py, train.py, generate.py
    finetune/    QLoRA fine-tune script for an open base model (Kaggle GPU)
    docs/        MODEL_CARD, API, TRAINING, ROADMAP
    tests_validators.py

Quick start (scratch track): `pip install -r requirements.txt && python prepare_data.py --mb 30 && python train.py --preset small`.
License: Apache-2.0 (code). See NOTICE for model weights.
