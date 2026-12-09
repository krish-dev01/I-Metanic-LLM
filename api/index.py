"""I Metanic LLM API front (Vercel Python function, stdlib only).
POST /v1/chat/completions (alias /api/chat)   {"messages":[{"role":"user","content":"hi"}], "max_tokens":256}
Auth: header  Authorization: Bearer <key>   (keys in env IMETANIC_API_KEYS, comma separated; IMETANIC_ADMIN_KEY for admin)
Chain: OWN_URL (own model host, OpenAI-style /v1/chat/completions) first, then Groq fallback (GROQ_API_KEY, GROQ_MODEL).
Privacy: by default NOTHING goes to the outside fallback. Only a request with "allow_fallback": true (and not "sensitive": true) may use it.
Branding: replies always say model "I-Metanic-LLM". The serving path is shown ONLY to the admin key as meta.path.
"""
import json, os, hmac, time, urllib.request
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from http.server import BaseHTTPRequestHandler
import validators
from urllib.parse import urlparse, parse_qs

def _route(path):
    u = urlparse(path); q = parse_qs(u.query).get('route')
    return ('/' + q[0] if q else u.path).rstrip('/')

NAME = "I-Metanic-LLM"

def _keys(var): return [k.strip() for k in os.environ.get(var, "").split(",") if k.strip()]
def _auth(h):
    tok = (h.get("Authorization") or "").removeprefix("Bearer ").strip()
    if not tok: return None
    admin = os.environ.get("IMETANIC_ADMIN_KEY", "")
    if admin and hmac.compare_digest(tok, admin): return "admin"
    return "user" if any(hmac.compare_digest(tok, k) for k in _keys("IMETANIC_API_KEYS")) else None

def _post(url, body, key=None, timeout=25):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", "User-Agent": "imetanic/1"})
    if key: req.add_header("Authorization", "Bearer " + key)
    with urllib.request.urlopen(req, timeout=timeout) as r: return json.loads(r.read())

SYSTEM = {"role": "system", "content": "You are I Metanic LLM. Answer in the user's language (English, Tamil or Tanglish)."}

def run_chain(messages, max_tokens, allow_fallback=False):
    msgs = [SYSTEM] + [m for m in messages if m.get("role") != "system"]
    own = os.environ.get("OWN_URL")
    if own:
        try:
            r = _post(own.rstrip("/") + "/v1/chat/completions", {"model": "own", "messages": msgs, "max_tokens": max_tokens}, os.environ.get("OWN_KEY"), 20)
            return r["choices"][0]["message"]["content"], "own"
        except Exception: pass
    gk = os.environ.get("GROQ_API_KEY")
    if gk and allow_fallback:
        r = _post("https://api.groq.com/openai/v1/chat/completions", {"model": os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b"), "messages": msgs, "max_tokens": max_tokens}, gk, 25)
        return r["choices"][0]["message"]["content"], "fallback"
    raise RuntimeError("no backend available")

class handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if _route(self.path).endswith("/models"):
            return self._send(200, {"object": "list", "data": [{"id": NAME, "object": "model", "owned_by": "imetanic"}]})
        self._send(200, {"name": NAME, "status": "ok", "docs": "https://github.com/krish-dev01/I-Metanic-LLM/blob/main/docs/API.md"})
    def do_POST(self):
        role = _auth(self.headers)
        if not role: return self._send(401, {"error": "invalid api key"})
        if _route(self.path).endswith("/validate"):   # rules only: no model, nothing leaves Vercel
            try:
                n = int(self.headers.get("Content-Length", 0)); d = json.loads(self.rfile.read(n) or b"{}")
                kind = d.get("kind"); fn = validators.CHECKS[kind]
                data = d.get("data", {}); extra = {k: v for k, v in d.items() if k in ("tax_rate", "known_invoice_nos", "price_history", "opening")}
                args = [data] if kind != "stock" else [data.get("movements", [])]
                issues = fn(*args, **extra)
            except Exception:
                return self._send(400, {"error": "bad request: send {kind: invoice|stock|loan|day_end, data: {...}}"})
            return self._send(200, {"model": NAME, "kind": kind, "ok": not any(i["severity"] == "error" for i in issues), "issues": issues})
        try:
            n = int(self.headers.get("Content-Length", 0)); d = json.loads(self.rfile.read(n) or b"{}")
            text, path = run_chain(d.get("messages", []), min(int(d.get("max_tokens", 256)), 1024), d.get("allow_fallback") is True and d.get("sensitive") is not True)
        except Exception:
            return self._send(502, {"error": "model unavailable"})
        out = {"id": "chatcmpl-" + os.urandom(6).hex(), "object": "chat.completion", "model": NAME, "created": int(time.time()),
               "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]}
        if role == "admin": out["meta"] = {"path": path}
        self._send(200, out)
