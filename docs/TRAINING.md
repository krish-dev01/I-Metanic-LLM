# Training
Scratch: `python prepare_data.py` then `python train.py --preset small`.
Fine-tune: run `finetune/qlora_kaggle.py` in a Kaggle GPU notebook (T4). Set `MAX_STEPS=20` first as a smoke test. Data: public sets listed in the script plus our own `data/own_examples.jsonl`. Check each dataset license before release.
