# API (OpenAI-style)
Base URL: https://i-metanic-llm.vercel.app  | Auth: `Authorization: Bearer <key>` (keys are issued by the owner).
## POST /v1/chat/completions   (alias: /api/chat)
Request: `{"messages":[{"role":"user","content":"Hello"}],"max_tokens":256,"allow_fallback":false}`
Response: OpenAI chat.completion shape: `id, object, created, model:"I-Metanic-LLM", choices[{index,message,finish_reason}]`.
Privacy flags: `allow_fallback` (default false) lets a request use the hosted fallback; `"sensitive":true` always blocks it. When no backend is allowed, status 502 `{"error":"model unavailable"}`.
Admin key responses add `meta.path` ("own" or "fallback").
## GET /v1/models  -> `{"object":"list","data":[{"id":"I-Metanic-LLM"}]}`
## POST /v1/validate  (optional tool, rules only, no model)
`{"kind":"invoice|stock|loan|day_end","data":{...},"tax_rate":0.05}` -> `{ok, issues[{code,severity,message,expected,found}]}`
## Errors
401 invalid key, 400 bad request, 502 model unavailable.
Not yet implemented: streaming, embeddings, speech, vision input. See ROADMAP.md.
