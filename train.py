"""Train. Presets: tiny (CPU smoke, ~1M), small (~10M, laptop CPU ok), base (~30M, GPU advised)."""
import argparse, time, math, os, numpy as np, torch
from slm.model import GPT, Config
P = {"tiny": (2, 2, 128, 128), "small": (6, 6, 384, 256), "base": (8, 8, 512, 256)}  # layers, heads, embd, block
ap = argparse.ArgumentParser()
ap.add_argument("--preset", default="small", choices=P)
ap.add_argument("--steps", type=int, default=5000)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--resume", action="store_true")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
tokv = len(__import__("json").load(open("data/tokenizer.json"))["merges"]) + 257
L, H, E, T = P[a.preset]
cfg = Config(tokv, T, L, H, E)
model = GPT(cfg).to(dev)
print(f"device={dev} params={model.n_params()/1e6:.2f}M")
tr = np.memmap("data/train.bin", dtype=np.uint16, mode="r"); va = np.memmap("data/val.bin", dtype=np.uint16, mode="r")
def batch(d):
    ix = np.random.randint(0, len(d) - T - 1, a.batch)
    x = torch.from_numpy(np.stack([d[i:i+T] for i in ix]).astype(np.int64))
    y = torch.from_numpy(np.stack([d[i+1:i+T+1] for i in ix]).astype(np.int64))
    return x.to(dev), y.to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
os.makedirs("out", exist_ok=True); ck = f"out/{a.preset}.pt"; start = 0
if a.resume and os.path.exists(ck):
    s = torch.load(ck, map_location=dev); model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); start = s["step"]
def lr_at(i):
    w = 100
    if i < w: return a.lr * (i + 1) / w
    return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (i - w) / max(1, a.steps - w))))
@torch.no_grad()
def evalv():
    model.eval(); l = sum(model(*batch(va))[1].item() for _ in range(10)) / 10; model.train(); return l
t0 = time.time(); log = open("out/loss_log.csv", "a")
for i in range(start, a.steps):
    for g in opt.param_groups: g["lr"] = lr_at(i)
    _, loss = model(*batch(tr)); opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    if i % 50 == 0: print(f"step {i} loss {loss.item():.3f} {time.time()-t0:.0f}s", flush=True)
    if i % 250 == 0 or i == a.steps - 1:
        v = evalv(); print(f"  val loss {v:.3f}"); log.write(f"{i},{loss.item():.4f},{v:.4f}\n"); log.flush()
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": i + 1, "cfg": cfg.__dict__}, ck)
