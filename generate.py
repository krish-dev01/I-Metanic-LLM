"""python generate.py --preset small --prompt "Once upon a time" """
import argparse, torch
from slm.model import GPT, Config
from slm.tokenizer import BPE
ap = argparse.ArgumentParser()
ap.add_argument("--preset", default="small"); ap.add_argument("--prompt", default="Once upon a time")
ap.add_argument("--max_new", type=int, default=200); ap.add_argument("--temp", type=float, default=0.8)
a = ap.parse_args()
s = torch.load(f"out/{a.preset}.pt", map_location="cpu"); m = GPT(Config(**s["cfg"])); m.load_state_dict(s["model"]); m.eval()
tok = BPE.load("data/tokenizer.json")
x = torch.tensor([tok.encode(a.prompt)])
print(tok.decode(m.generate(x, a.max_new, a.temp, stop_id=tok.eot_id)[0].tolist()))
