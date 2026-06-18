"""MedCard transliteration microservice.

English (Latin/phonetic) -> Indic-script transliteration (NOT translation),
powered by AI4Bharat IndicXlit (Apache-2.0), served over a tiny FastAPI app.

Mirrors the conventions of the sibling `medcard-render` service:
  * a single shared-secret header gates every request except /healthz
  * the secret is compared in constant time and the check fails closed
  * /healthz is never gated and reports basic liveness/readiness
  * the heavy resource (here: the XlitEngine, there: Chromium) is loaded ONCE
    at startup and reused for the life of the process.

FIXED API CONTRACT (the MedCard app calls this — do not change shapes/order):
  POST /transliterate
    header: x-translit-secret: <TRANSLIT_SHARED_SECRET>
    body:   { "words": string[], "lang": "gu" | "hi", "topk"?: int }
    -> 200 { "results": string[] }                         (topk omitted/1)
    -> 200 { "results": string[], "suggestions": string[][] } (topk > 1)
  results has the SAME length and order as words. results[i] is the best
  transliteration of words[i]. A word that is empty or contains no a-z letters
  is passed through unchanged.
"""

from __future__ import annotations

import hmac
import os
import re
import threading
from typing import Optional

from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Config / limits
# ---------------------------------------------------------------------------

SUPPORTED_LANGS = ("gu", "hi")

# Word-level inference only. These caps mirror the "fail-closed, bounded input"
# posture of medcard-render's zod schema (small, explicit bounds; reject larger).
MAX_WORDS = 32
MAX_WORD_LEN = 64
MAX_TOPK = 10  # IndicXlit is built with beam_width=10 below.

# The shared secret. Like medcard-render's RENDER_SHARED_SECRET, real values
# live ONLY in Coolify env. If unset we treat every request as misconfigured
# and fail closed (401) — the service still starts so /healthz stays useful.
SHARED_SECRET = os.environ.get("TRANSLIT_SHARED_SECRET", "")

# Only ASCII letters are transliterable phonetic input. Anything with no a-z/A-Z
# (digits, punctuation, already-Indic text, empty) is passed through untouched.
_HAS_LATIN = re.compile(r"[a-zA-Z]")


# ---------------------------------------------------------------------------
# Engine holder — loaded once, reused. IndicXlit model load is slow + a few
# hundred MB, so this NEVER happens per request (baked into the image at build).
# ---------------------------------------------------------------------------


class EngineHolder:
    def __init__(self) -> None:
        self.engine = None
        self.error: Optional[str] = None
        # IndicXlit's underlying fairseq model is not guaranteed thread-safe for
        # concurrent inference; serialize calls with a lock. Word-level inference
        # is fast, so this is not a real throughput concern.
        self.lock = threading.Lock()
        # In-process cache of (lang, lowercased-word) -> list[candidate].
        # Names repeat constantly across a hospital's births; this avoids
        # recomputing them. Plain dict guarded by the same lock.
        self.cache: dict[tuple[str, str], list[str]] = {}

    def load(self) -> None:
        try:
            # Imported lazily so the module (and /healthz) still load even if the
            # heavy dependency is missing in a given environment.
            from ai4bharat.transliteration import XlitEngine

            # src_script_type="en" => input is romanized English, output is Indic
            # script. beam_width=10 gives us up to 10 candidates for topk.
            self.engine = XlitEngine(
                list(SUPPORTED_LANGS),
                beam_width=10,
                src_script_type="en",
            )
        except Exception as exc:  # noqa: BLE001 - surface any load failure via /healthz
            self.error = f"{type(exc).__name__}: {exc}"
            self.engine = None

    @property
    def loaded(self) -> bool:
        return self.engine is not None

    def _candidates(self, lang: str, word: str, topk: int) -> list[str]:
        """Return up to `topk` candidates for one word, best first.

        IndicXlit's `translit_word(word, lang_code, topk)` on a multi-lang engine
        returns either a list of candidates (when lang_code is an explicit single
        language) or a dict {lang: [candidates]}. We handle both shapes.
        """
        assert self.engine is not None
        key = (lang, word.lower())
        cached = self.cache.get(key)
        if cached is not None:
            return cached[:topk]

        raw = self.engine.translit_word(word, lang_code=lang, topk=max(topk, 1))
        if isinstance(raw, dict):
            cands = raw.get(lang) or next(iter(raw.values()), [])
        else:
            cands = raw
        cands = [c for c in (cands or []) if isinstance(c, str) and c]
        if not cands:
            # Defensive fallback: never drop a word — echo the original.
            cands = [word]
        # Cache the full candidate list (capped at MAX_TOPK so the cache entry is
        # reusable for any topk the caller asks for next time).
        self.cache[key] = cands[:MAX_TOPK]
        return self.cache[key][:topk]

    def transliterate(
        self, words: list[str], lang: str, topk: int
    ) -> tuple[list[str], list[list[str]]]:
        results: list[str] = []
        suggestions: list[list[str]] = []
        with self.lock:
            for word in words:
                # Pass through anything with no Latin letters (empty, digits,
                # punctuation, already-Indic) unchanged — preserves order/length.
                if not word or not _HAS_LATIN.search(word):
                    results.append(word)
                    suggestions.append([word])
                    continue
                cands = self._candidates(lang, word, topk)
                results.append(cands[0])
                suggestions.append(cands)
        return results, suggestions


HOLDER = EngineHolder()


# ---------------------------------------------------------------------------
# Auth — constant-time shared-secret check, fails closed (mirrors
# medcard-render/src/lib/verify-secret.ts). Missing/wrong/unset -> False.
# ---------------------------------------------------------------------------


def verify_secret(provided: Optional[str], expected: str) -> bool:
    if not provided or not expected:
        return False
    return hmac.compare_digest(provided, expected)


# ---------------------------------------------------------------------------
# Request/response models
# ---------------------------------------------------------------------------


class TransliterateBody(BaseModel):
    # Caps are enforced in the handler (so oversize -> a clean 400 with `issues`,
    # not pydantic's 422). A loose Field guard keeps absurd payloads from being
    # fully materialized before we check.
    words: list[str] = Field(..., max_length=10_000)
    lang: str
    topk: int = 1


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(title="medcard-translit", docs_url=None, redoc_url=None, openapi_url=None)


@app.on_event("startup")
def _startup() -> None:
    # Load the engine once. In the Docker image the model weights are already
    # cached locally (baked at build), so this is fast; in a fresh local env it
    # may download a few hundred MB on first boot.
    HOLDER.load()


@app.get("/healthz")
def healthz() -> dict:
    # Never gated. `model_loaded` lets Coolify / monitoring tell "process up"
    # apart from "model ready". ok is true once the process is serving.
    body: dict = {
        "ok": True,
        "service": "medcard-translit",
        "model_loaded": HOLDER.loaded,
        "langs": list(SUPPORTED_LANGS),
        "cache_size": len(HOLDER.cache),
    }
    if HOLDER.error:
        body["model_error"] = HOLDER.error
    return body


@app.post("/transliterate")
def transliterate(
    body: TransliterateBody,
    x_translit_secret: Optional[str] = Header(default=None),
) -> JSONResponse:
    # --- auth (fail closed) ---
    if not verify_secret(x_translit_secret, SHARED_SECRET):
        return JSONResponse(status_code=401, content={"error": "unauthorized"})

    # --- validation (bounded, explicit; mirror medcard-render's 400 shape) ---
    issues: list[str] = []
    if body.lang not in SUPPORTED_LANGS:
        issues.append(f"lang: must be one of {list(SUPPORTED_LANGS)}")
    if len(body.words) > MAX_WORDS:
        issues.append(f"words: at most {MAX_WORDS} items")
    topk = body.topk
    if topk < 1 or topk > MAX_TOPK:
        issues.append(f"topk: must be between 1 and {MAX_TOPK}")
    for i, w in enumerate(body.words):
        if not isinstance(w, str):
            issues.append(f"words.{i}: must be a string")
        elif len(w) > MAX_WORD_LEN:
            issues.append(f"words.{i}: at most {MAX_WORD_LEN} chars")
    if issues:
        return JSONResponse(
            status_code=400, content={"error": "invalid body", "issues": issues}
        )

    # --- readiness ---
    if not HOLDER.loaded:
        return JSONResponse(
            status_code=503,
            content={"error": "model not loaded", "detail": HOLDER.error},
        )

    # --- inference ---
    try:
        results, suggestions = HOLDER.transliterate(body.words, body.lang, topk)
    except Exception:  # noqa: BLE001
        return JSONResponse(status_code=500, content={"error": "transliterate failed"})

    payload: dict = {"results": results}
    if topk > 1:
        payload["suggestions"] = suggestions
    return JSONResponse(content=payload)


# ---------------------------------------------------------------------------
# Local entrypoint: `python -m app.main`. In Docker we run uvicorn directly.
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8090"))
    uvicorn.run(app, host=host, port=port)
