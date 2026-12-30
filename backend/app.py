"""The detection service for the Chrome extension. It runs on the user's own PC and is not reachable from the network.

    python -m backend.app                          # the model in data/models/xlmr_b3, http://127.0.0.1:8765
    python -m backend.app --regex-only             # without the language model: names, addresses, passwords are not found

    GET  /health   {status, model, complete, max_chars, versions}
    POST /detect   {"text": "...", "personal": false, "language": "en"}      en, si or ta: the language of the warning, not of the text
         -> the warning of src/detect/warn.py (level, title, summary, together, items) and
            items[].mask   the mask of this value, such as "[NAME_1]"
            masked         the text with every value masked
            complete       false when the language model did not take part; `note` then says what was not checked
            ms             time for detection
            items[].explainable   true when POST /explain has something to add: the language model took part
    POST /explain  {"text": "...", "start": 14}      `start` = first position of one value, from items[].spans
         -> which words moved the language model (SHAP, src/detect/explain.py): value {start, end, share}, words [{start, end, share}],
            score, base, value_only, words_only, ms. Takes seconds: only when the user asks.

Offsets: `items[].spans` count UTF-16 units, so they fit JavaScript's text.slice(start, end), also after an emoji and for text
that is not in NFC form. (Everywhere else in this project offsets are code points over NFC text.)

Privacy
  * the text and the values are never logged or stored; errors name the kind of the error only
  * the service listens on 127.0.0.1 only, and refuses other host names (a website could point its own name to this PC)
  * requests from websites are refused, only browser extensions may ask (`--origin` limits it to one)
  * a NIC's birth date and sex are only in the answer with "personal": true
  * no API pages (/docs), because they load code from the internet
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import logging
import re
import threading
import time
import unicodedata
from collections.abc import Callable
from bisect import bisect_right
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, BeforeValidator, StrictBool, StrictInt
from starlette.middleware.cors import CORSMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware

from src.common.paths import path
from src.detect.explain import EXPLAIN_VERSION, Explainer, can_explain
from src.detect.merge import MERGE_VERSION, Detector
from src.detect.regex_engine import Detection
from src.detect.warn import LANGUAGES, WARN_VERSION, decoded, mask, say, tags, warn

API_VERSION = "1.2"
HOST, PORT = "127.0.0.1", 8765
MAX_CHARS = 20_000
EXTENSIONS = r"chrome-extension://[a-p]{32}"
WARM_UP = "mage nama Kamal, call 0774829163"
REGEX_ONLY = "The language model is not running. Names, addresses, passwords and bank accounts were not checked."

log = logging.getLogger("backend")


# ------------------------------------------------------------ offsets

def utf16(text: str) -> list[int]:
    """For every code point position (and the end) the position JavaScript uses."""
    out = [0]
    for c in text:
        out.append(out[-1] + (2 if c > "\uffff" else 1))
    return out


def _starts_cluster(c: str) -> bool:
    """False for a character that NFC may join to the one before it: vowel signs, accents, Korean vowels and endings."""
    return not (unicodedata.combining(c) or unicodedata.category(c)[0] == "M" or "\u1160" <= c <= "\u11ff")


def as_nfc(text: str) -> tuple[str, Callable[[int, int], tuple[int, int]]]:
    """(the text in NFC form, which the layers expect; a function that brings a span back to `text` as it was typed)"""
    clean, same = unicodedata.normalize("NFC", text), lambda start, end: (start, end)
    if clean == text:
        return text, same
    cuts = [i for i, c in enumerate(text) if i == 0 or _starts_cluster(c)] + [len(text)]
    parts = [unicodedata.normalize("NFC", text[a:b]) for a, b in zip(cuts, cuts[1:])]
    if "".join(parts) != clean:
        return text, same
    ends = [0]
    for p in parts:
        ends.append(ends[-1] + len(p))
    return clean, lambda start, end: (cuts[bisect_right(ends, start) - 1], cuts[bisect_right(ends, end - 1)])


def _back(found: list[Detection], back) -> list[Detection]:
    out, last = [], 0
    for d in sorted(found, key=lambda d: d.start):
        start, end = back(d.start, d.end)
        out.append(replace(d, start=max(last, start), end=end))         # two values can share one cluster
        last = end
    return out


def find(detector, text: str) -> list[Detection]:
    """Detections with offsets in `text` as it was typed."""
    clean, back = as_nfc(text)
    return _back(detector(clean), back)


# ------------------------------------------------------------ service

def _no_broken_halves(value):
    """Half an emoji (a lone surrogate) is no valid text: replace it, the length stays the same."""
    return re.sub("[\ud800-\udfff]", "\ufffd", value) if isinstance(value, str) else value


class Prompt(BaseModel):
    text: Annotated[str, BeforeValidator(_no_broken_halves)]
    personal: StrictBool = False
    language: Literal[LANGUAGES] = "en"


class Question(BaseModel):
    text: Annotated[str, BeforeValidator(_no_broken_halves)]
    start: StrictInt


def check(detector, text: str, personal: bool = False, language: str = "en") -> dict:
    """The answer of POST /detect for one text."""
    began = time.perf_counter()
    found = find(detector, text)
    ms = round((time.perf_counter() - began) * 1000, 1)
    answer, names, at = warn(found, language=language), tags(text, found), utf16(text)
    says = {d.start: decoded(d, language) for d in found if d.decoded}
    explainable = {d.start for d in found if can_explain(d)}
    for item in answer["items"]:
        first = item["spans"][0][0]
        item["mask"] = names[first]
        item["explainable"] = first in explainable
        if personal and first in says:
            item["decoded"] = says[first]
        item["spans"] = [[at[a], at[b]] for a, b in item["spans"]]
    complete = detector.tagger is not None
    return {**answer, "masked": mask(text, found)[0], "complete": complete, "note": "" if complete else say(language, REGEX_ONLY), "ms": ms}


def explain(detector, explainer, text: str, start: int, lock=None) -> dict | None:
    """The answer of POST /explain. None when no value starts there or a rule alone found it."""
    began = time.perf_counter()
    clean, back = as_nfc(text)
    with lock or contextlib.nullcontext():
        found = detector(clean)
    at = utf16(text)
    for d, typed in zip(found, _back(found, back)):
        if at[typed.start] == start and can_explain(d):
            e = explainer.detection(clean, d)
            spans = lambda a, b: dict(zip(("start", "end"), (at[i] for i in back(a, b))))  # noqa: E731
            return {**e, "value": {**spans(d.start, d.end), "share": e["value"]},
                    "words": [{**spans(w["start"], w["end"]), "share": w["share"]} for w in e["words"]],
                    "ms": round((time.perf_counter() - began) * 1000)}
    return None


def create_app(detector, model: str | None = None, origin: str | None = None) -> FastAPI:
    """`detector` = src.detect.merge.Detector. `origin` = the only extension that may ask, None = every extension."""
    app = FastAPI(title="PII warning service", version=API_VERSION, docs_url=None, redoc_url=None, openapi_url=None)
    allowed = re.compile(re.escape(origin) if origin else EXTENSIONS)
    one_at_a_time = threading.Lock()                 # the tokenizer cannot be used by two threads at once
    explaining = threading.Lock()                    # one explanation at a time; normal checks go in between
    explainer = Explainer(detector.tagger, one_at_a_time) if hasattr(detector.tagger, "tokenizer") else None

    @app.middleware("http")
    async def guard(request: Request, call_next):
        sender = request.headers.get("origin")
        if sender is not None and not allowed.fullmatch(sender):
            return JSONResponse({"error": "origin", "message": "This website may not use the service."}, 403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response

    app.add_middleware(CORSMiddleware, allow_origin_regex=allowed.pattern, allow_methods=["GET", "POST"], allow_headers=["content-type"])
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.exception_handler(RequestValidationError)
    async def bad_request(request: Request, error: RequestValidationError):
        # FastAPI's own answer repeats the input
        return JSONResponse({"error": "request", "message": 'Send JSON such as {"text": "..."}.'}, 422)

    @app.exception_handler(HTTPException)
    async def refused(request: Request, error: HTTPException):
        return JSONResponse(error.detail, error.status_code)

    def not_too_long(text: str) -> None:
        if len(text) > MAX_CHARS:
            raise HTTPException(413, {"error": "too_long", "message": f"The text is longer than {MAX_CHARS:,} characters. It was not checked."})

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model": model, "complete": detector.tagger is not None, "max_chars": MAX_CHARS,
                "versions": {"api": API_VERSION, "merge": MERGE_VERSION, "warn": WARN_VERSION, "explain": EXPLAIN_VERSION}}

    @app.post("/detect")
    def detect(prompt: Prompt) -> dict:
        not_too_long(prompt.text)
        try:
            with one_at_a_time:
                return check(detector, prompt.text, prompt.personal, prompt.language)
        except Exception as e:  # noqa: BLE001
            log.error("detection failed: %s", type(e).__name__)      # the message of an error can hold the text
        raise HTTPException(500, {"error": "failed", "message": "The text could not be checked."})

    @app.post("/explain")
    def explain_one(question: Question) -> dict:
        not_too_long(question.text)
        answer = None
        if explainer:
            try:
                with explaining:
                    answer = explain(detector, explainer, question.text, question.start, one_at_a_time)
            except Exception as e:  # noqa: BLE001
                log.error("explanation failed: %s", type(e).__name__)
                raise HTTPException(500, {"error": "failed", "message": "The explanation could not be made."}) from None
        if answer is None:
            raise HTTPException(404, {"error": "nothing", "message": "The language model did not take part in this answer: the reason is the rule."})
        return answer

    return app


def load(model_dir: Path, regex_only: bool = False) -> tuple[Detector, str | None]:
    if regex_only:
        return Detector(), None
    if not (model_dir / "config.json").exists():
        raise SystemExit(f"No model in {model_dir}. Give --model, or --regex-only to run without it.")
    detector = Detector.load(model_dir)
    detector(WARM_UP)                                # the first run is slow: do it before the first request
    return detector, model_dir.name


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m backend.app", description="Detection service on this PC only.")
    p.add_argument("--model", type=Path, default=path("models", "xlmr_b3"))
    p.add_argument("--regex-only", action="store_true", help="run without the language model")
    p.add_argument("--port", type=int, default=PORT)
    p.add_argument("--origin", help="the only extension that may ask, such as chrome-extension://<id>")
    a = p.parse_args(argv)
    import uvicorn
    detector, name = load(a.model, a.regex_only)
    print(f"Ready on http://{HOST}:{a.port} with {name or 'the regex layer only'}. Stop with Ctrl+C.", flush=True)
    if name:                                         # its first import takes seconds: do it while the user is still typing
        threading.Thread(target=importlib.import_module, args=("shap",), daemon=True).start()
    uvicorn.run(create_app(detector, name, a.origin), host=HOST, port=a.port, log_level="warning", access_log=False)


if __name__ == "__main__":
    main()
