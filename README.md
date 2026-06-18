# medcard-translit

MedCard's transliteration engine: turns romanized **English phonetic** words into
**Indic script** (Gujarati / Hindi). This is transliteration, **not** translation —
`praharsh` → `પ્રહર્ષ` (gu) / `प्रहर्ष` (hi), not "the meaning of praharsh".

Powered by [AI4Bharat **IndicXlit**](https://github.com/AI4Bharat/IndicXlit)
(`ai4bharat-transliteration`, Apache-2.0). Runs fully offline on CPU — word-level
inference is fast enough that no GPU is needed.

It mirrors the sibling `medcard-render` service: one shared-secret header gates
every request, the secret is checked in constant time and **fails closed**,
`/healthz` is never gated, and the heavy resource (the model engine) is loaded
**once** at startup and reused.

## API

### `POST /transliterate`

**Auth:** required. Send the shared secret in the `x-translit-secret` header
(`TRANSLIT_SHARED_SECRET`, set in Coolify only). Fails closed:
missing / wrong / unconfigured secret → `401 {"error":"unauthorized"}`.

**Request body (JSON):**

| field | type | default | notes |
|---|---|---|---|
| `words` | string[] | required | max 32 items; each item max 64 chars |
| `lang` | `"gu"` \| `"hi"` | required | output script |
| `topk` | int 1–10 | 1 | candidates per word |

Invalid body → `400 {"error":"invalid body","issues":[...]}`.

**Response:** `200`.

- With `topk` omitted or `1`:
  ```json
  { "results": ["પ્રહર્ષ", "આદિત્ય"] }
  ```
- With `topk > 1`, an extra `suggestions` array (top-k per word, best first) is
  added for a future suggestion dropdown:
  ```json
  {
    "results":     ["પ્રહર્ષ", "આદિત્ય"],
    "suggestions": [["પ્રહર્ષ", "પ્રહર્શ", ...], ["આદિત્ય", "આદિત્યા", ...]]
  }
  ```

`results` has the **same length and order** as `words`, and `results[i]` is the
best transliteration of `words[i]`. A word that is empty or contains no `a-z`
letters (digits, punctuation, already-Indic text) is **passed through unchanged**.
Repeated words are served from a small in-process cache (names repeat a lot).

**Errors:**
- `400 {"error":"invalid body","issues":[...]}` — bad `lang`, too many words,
  oversized word, or out-of-range `topk`.
- `401 {"error":"unauthorized"}` — bad/missing/unconfigured secret.
- `503 {"error":"model not loaded","detail":...}` — engine failed to load
  (check `/healthz` `model_error`).
- `500 {"error":"transliterate failed"}` — unexpected inference error.

### `GET /healthz`

No auth. Reports liveness and whether the model is ready:

```json
{
  "ok": true,
  "service": "medcard-translit",
  "model_loaded": true,
  "langs": ["gu", "hi"],
  "cache_size": 0
}
```

(`model_error` is included if the engine failed to load.)

## Run locally

The model pulls **CPU-only torch**; install it from the PyTorch CPU index first
so you don't drag in multi-GB CUDA wheels:

```sh
python -m venv .venv && source .venv/bin/activate
pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

TRANSLIT_SHARED_SECRET=dev-secret uvicorn app.main:app --port 8090
```

First boot in a fresh env downloads the IndicXlit gu+hi weights (a few hundred
MB) into the ai4bharat cache; subsequent boots are fast. (In Docker the weights
are baked into the image at build time — see below.)

### Curl example

```sh
curl -X POST localhost:8090/transliterate \
  -H "x-translit-secret: $TRANSLIT_SHARED_SECRET" \
  -H "content-type: application/json" \
  -d '{"words":["praharsh","aditya"],"lang":"gu","topk":3}'
```

## Deploy on Coolify

Deploy as its own service from this repo's `Dockerfile`:

1. New service → from this repository, Dockerfile build.
2. Set `TRANSLIT_SHARED_SECRET` (the same value the MedCard app sends).
   Optionally override `HOST` / `PORT` (defaults `0.0.0.0:8090`).
3. Keep it **internal-only** (no public domain) — the MedCard app and worker
   call it over the internal network, exactly like `medcard-render`.
4. Coolify health-checks `GET /healthz`.

### Cost / sizing notes

- **Build time / image size:** the build (a) installs CPU torch (~200 MB) and
  (b) **bakes the IndicXlit gu+hi model weights** into the image at build time
  (a `python -c` snippet instantiates `XlitEngine(['gu','hi'])` so weights are
  cached in `/app/.xlit_models`, not downloaded on first request). Expect the
  final image to be roughly **~2–3 GB** (python-slim + torch + fairseq deps +
  model weights). The model download happens **once, at build**, not per
  request or per boot.
- **RAM:** budget **~1–2 GB** RAM for the running container (torch + the loaded
  gu+hi models in memory). Give the boot a generous start period (the
  HEALTHCHECK uses 60s) — the model loads into memory at startup.
- **Latency:** CPU, **word-level** only. Expect roughly tens of milliseconds per
  uncached word; repeated words are near-instant from the in-process cache. Send
  batches (the form's name fields) in one request.
- **Concurrency:** a single loaded engine, inference serialized by a lock.
  Word-level work is fast, so this is fine for the form's call pattern. If load
  ever grows, scale by running more replicas (each loads its own engine).

## Verify after deploy (owner checklist)

These were written from the documented IndicXlit API but **could not be run in
the build environment** (multi-GB torch + model download). Confirm on the first
real deploy:

1. **Package version:** `ai4bharat-transliteration==1.1.3` installs cleanly with
   CPU torch 2.2.2 on python 3.11-slim. If pip resolves a conflicting torch,
   adjust the pinned torch version in the `Dockerfile` (step 1).
2. **`translit_word` return shape:** the code handles both a `dict {lang: [...]}`
   and a plain `list` from `engine.translit_word(word, lang_code=lang, topk=k)`.
   Hit `/transliterate` once and confirm `results` are real Gujarati/Hindi
   script (not echoed Latin). If the shape differs, adjust `_candidates()` in
   `app/main.py`.
3. **Model cache path:** confirm the build log prints
   "IndicXlit gu+hi model cached at /app/.xlit_models" and that the runtime
   container does **not** hit the network on first request (i.e. weights really
   were baked in). If ai4bharat ignores `XLIT_HOME`, find the actual cache dir
   it used in the build and copy/keep it in the image.
4. **Quality spot-check:** transliterate a handful of real baby names in gu and
   hi and eyeball them with a native reader before wiring the dropdown to staff.
