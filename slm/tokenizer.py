"""Byte-level BPE tokenizer, written from scratch (no external tokenizer libs)."""
import json, re
from collections import Counter

PAT = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?\d+| ?[^\sA-Za-z\d]+|\s+(?!\S)|\s+""")
EOT = "<|endoftext|>"

class BPE:
    def __init__(self, merges=None):
        self.merges = merges or []           # list of (a, b) token-id pairs
        self.rank = {tuple(m): i for i, m in enumerate(self.merges)}
        self.cache = {}
    @property
    def vocab_size(self):
        return 256 + len(self.merges) + 1     # last id = EOT
    @property
    def eot_id(self):
        return 256 + len(self.merges)

    def train(self, text, vocab_size=4096, log=print):
        words = Counter(PAT.findall(text))
        seqs = {w: list(w.encode("utf-8")) for w in words}
        n_merges = vocab_size - 257
        for i in range(n_merges):
            pairs = Counter()
            for w, s in seqs.items():
                c = words[w]
                for a, b in zip(s, s[1:]):
                    pairs[(a, b)] += c
            if not pairs: break
            best = max(pairs, key=pairs.get)
            new = 256 + i
            self.merges.append(best)
            for w, s in seqs.items():
                j, out = 0, []
                while j < len(s):
                    if j < len(s) - 1 and (s[j], s[j + 1]) == best:
                        out.append(new); j += 2
                    else:
                        out.append(s[j]); j += 1
                seqs[w] = out
            if i % 500 == 0: log(f"merge {i}/{n_merges}")
        self.rank = {tuple(m): i for i, m in enumerate(self.merges)}
        self.cache = {}

    def _word(self, w):
        if w in self.cache: return self.cache[w]
        s = list(w.encode("utf-8"))
        while len(s) > 1:
            cand = [(self.rank[p], k) for k, p in enumerate(zip(s, s[1:])) if p in self.rank]
            if not cand: break
            r, k = min(cand)
            s = s[:k] + [256 + r] + s[k + 2:]
        self.cache[w] = s
        return s

    def encode(self, text):
        out = []
        for w in PAT.findall(text):
            out.extend(self._word(w))
        return out

    def decode(self, ids):
        table = {i: bytes([i]) for i in range(256)}
        for i, (a, b) in enumerate(self.merges):
            table[256 + i] = table[a] + table[b]
        return b"".join(table[i] for i in ids if i in table).decode("utf-8", errors="replace")

    def save(self, path):
        json.dump({"merges": self.merges}, open(path, "w"))
    @classmethod
    def load(cls, path):
        return cls([tuple(m) for m in json.load(open(path))["merges"]])
