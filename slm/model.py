"""Small GPT (decoder-only transformer) in plain PyTorch. Random init, no pretrained weights."""
import math, torch, torch.nn as nn, torch.nn.functional as F
from dataclasses import dataclass, asdict

@dataclass
class Config:
    vocab_size: int = 4096
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.0

class Block(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.n1, s.n2 = nn.LayerNorm(c.n_embd), nn.LayerNorm(c.n_embd)
        s.qkv = nn.Linear(c.n_embd, 3 * c.n_embd, bias=False)
        s.proj = nn.Linear(c.n_embd, c.n_embd, bias=False)
        s.fc = nn.Linear(c.n_embd, 4 * c.n_embd, bias=False)
        s.out = nn.Linear(4 * c.n_embd, c.n_embd, bias=False)
        s.h, s.dp = c.n_head, c.dropout
    def forward(s, x):
        B, T, C = x.shape
        q, k, v = s.qkv(s.n1(x)).split(C, dim=2)
        q, k, v = (t.view(B, T, s.h, C // s.h).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=s.dp if s.training else 0.0)
        x = x + s.proj(y.transpose(1, 2).reshape(B, T, C))
        return x + s.out(F.gelu(s.fc(s.n2(x))))

class GPT(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.c = c
        s.tok = nn.Embedding(c.vocab_size, c.n_embd)
        s.pos = nn.Embedding(c.block_size, c.n_embd)
        s.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layer))
        s.nf = nn.LayerNorm(c.n_embd)
        s.head = nn.Linear(c.n_embd, c.vocab_size, bias=False)
        s.head.weight = s.tok.weight           # weight tying
        s.apply(s._init)
    def _init(s, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)
    def n_params(s):
        return sum(p.numel() for p in s.parameters())
    def forward(s, idx, targets=None):
        B, T = idx.shape
        x = s.tok(idx) + s.pos(torch.arange(T, device=idx.device))
        for b in s.blocks: x = b(x)
        logits = s.head(s.nf(x))
        loss = None if targets is None else F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss
    @torch.no_grad()
    def generate(s, idx, max_new=200, temperature=0.8, top_k=40, stop_id=None):
        for _ in range(max_new):
            logits, _ = s(idx[:, -s.c.block_size:])
            logits = logits[:, -1] / max(temperature, 1e-6)
            if top_k:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = -float("inf")
            nxt = torch.multinomial(F.softmax(logits, -1), 1)
            idx = torch.cat([idx, nxt], 1)
            if stop_id is not None and nxt.item() == stop_id: break
        return idx
