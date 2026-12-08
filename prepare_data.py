"""Download public story text (data only), train our BPE, tokenize to .bin files.
Usage: python prepare_data.py [--mb 30] [--vocab 4096]"""
import argparse, os, urllib.request, numpy as np
from slm.tokenizer import BPE, EOT
URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-train.txt"
ap = argparse.ArgumentParser()
ap.add_argument("--mb", type=float, default=30, help="how many MB of text to use")
ap.add_argument("--vocab", type=int, default=4096)
ap.add_argument("--local", help="use your own text file instead of downloading")
a = ap.parse_args()
os.makedirs("data", exist_ok=True)
raw = "data/raw.txt"
if a.local:
    text = open(a.local, encoding="utf-8").read()[: int(a.mb * 1e6)]
else:
    n = int(a.mb * 1e6)
    req = urllib.request.Request(URL, headers={"Range": f"bytes=0-{n}"})
    text = urllib.request.urlopen(req).read().decode("utf-8", errors="ignore")
    text = text[: text.rfind(EOT)] if EOT in text else text
open(raw, "w", encoding="utf-8").write(text)
stories = [s.strip() for s in text.split(EOT) if s.strip()]
print(len(stories), "stories")
tok = BPE(); tok.train("\n".join(stories[:5000]), a.vocab); tok.save("data/tokenizer.json")
ids = []
for s in stories: ids.extend(tok.encode(s)); ids.append(tok.eot_id)
arr = np.array(ids, dtype=np.uint16); cut = int(len(arr) * 0.98)
arr[:cut].tofile("data/train.bin"); arr[cut:].tofile("data/val.bin")
print("tokens:", len(arr), "vocab:", tok.vocab_size)
