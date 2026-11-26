"""Spend report from the call log, priced per model and per served tier (standard vs Flex).

    python -m src.llm.cost                    # all logged calls
    python -m src.llm.cost --since 2026-11-21 # from a date (UTC)
    python -m src.llm.cost --run tr-nemotron  # runs whose id starts with this

Uses [pricing] and [budget] in configs/llm.toml. Thinking tokens are billed as output.
[budget].credits_usd is the Google credit (Vertex/Gemini). Providers with their own prepaid balance
([budget.providers.<name>], e.g. deepseek) are reported separately and never counted against it.
Cached answers cost nothing and are not counted. This is an estimate from the API's token
counts at list price; the Billing console is the authority (it may also apply promotions).
"""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from collections import defaultdict
from pathlib import Path

from ..common.paths import logs_dir
from .config import DEFAULT_CONFIG

FLEX = "ON_DEMAND_FLEX"


def load_pricing(path: Path = DEFAULT_CONFIG) -> tuple[dict, float | None]:
    data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    return data.get("pricing", {}), (data.get("budget") or {}).get("credits_usd")


def load_provider_budgets(path: Path = DEFAULT_CONFIG) -> dict[str, dict]:
    """{provider: {"credits_usd": float, "since": "ISO time or ''"}} from [budget.providers.*].
    `since`: only calls logged at/after this time count against that balance (set it when you top up)."""
    data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    return {k: dict(v) for k, v in ((data.get("budget") or {}).get("providers") or {}).items()}


def provider_of(model: str | None) -> str:
    return (model or "").split(":", 1)[0]


def call_cost(entry: dict, pricing: dict) -> float | None:
    p = pricing.get(entry.get("model"))
    if p is None or entry.get("cached"):
        return None if p is None else 0.0
    flex = entry.get("traffic_type") == FLEX
    pin = p.get("flex_input", p["input"]) if flex else p["input"]
    pout = p.get("flex_output", p["output"]) if flex else p["output"]
    out_tokens = (entry.get("output_tokens") or 0) + (entry.get("thinking_tokens") or 0)
    return (entry.get("input_tokens") or 0) / 1e6 * pin + out_tokens / 1e6 * pout


def report(log: Path, since: str | None = None, run: str | None = None) -> dict:
    pricing, credits = load_pricing()
    own = load_provider_budgets()
    own_spent = {p: 0.0 for p in own}
    rows: dict = defaultdict(lambda: {"calls": 0, "flex_calls": 0, "input_tokens": 0, "output_tokens": 0,
                                      "usd": 0.0})
    unpriced = set()
    for line in open(log, encoding="utf-8"):
        e = json.loads(line)
        if since and e.get("ts", "") < since:
            continue
        if run and not (e.get("run_id") or "").startswith(run):
            continue
        if e.get("cached") or e.get("error"):
            continue
        c = call_cost(e, pricing)
        if c is None:
            if not e.get("model", "").startswith("mock"):
                unpriced.add(e.get("model"))
            continue
        r = rows[e["model"]]
        r["calls"] += 1
        r["flex_calls"] += e.get("traffic_type") == FLEX
        r["input_tokens"] += e.get("input_tokens") or 0
        r["output_tokens"] += (e.get("output_tokens") or 0) + (e.get("thinking_tokens") or 0)
        r["usd"] += c
        prov = provider_of(e.get("model"))
        if prov in own and e.get("ts", "") >= str(own[prov].get("since") or ""):
            own_spent[prov] += c
    total = sum(r["usd"] for r in rows.values())
    google = sum(r["usd"] for m, r in rows.items() if provider_of(m) not in own)
    out = {"models": {m: {**r, "usd": round(r["usd"], 2)} for m, r in rows.items()},
           "total_usd": round(total, 2), "unpriced_models": sorted(unpriced)}
    if credits is not None and not since and not run:
        out["credits_usd"] = credits
        out["remaining_usd"] = round(credits - google, 2)     # Google credit only
        out["providers"] = {p: {"credits_usd": b.get("credits_usd"), "since": b.get("since") or None,
                                "spent_usd": round(own_spent[p], 2),
                                "remaining_usd": round(float(b.get("credits_usd") or 0) - own_spent[p], 2)}
                            for p, b in own.items()}
    return out


def remaining_for(log: Path, providers: set[str]) -> float | None:
    """Smallest estimated remaining balance among the providers a run uses (Google credit for
    vertex/gemini, the provider's own balance otherwise). None if nothing is known."""
    if not Path(log).exists():
        return None
    r = report(log)
    vals = []
    for p in providers:
        if p == "mock":
            continue
        if p in r.get("providers", {}):
            vals.append(r["providers"][p]["remaining_usd"])
        elif r.get("remaining_usd") is not None:
            vals.append(r["remaining_usd"])
    return min(vals) if vals else None


def deepseek_balance() -> float:
    """Live DeepSeek balance in USD (GET /user/balance). Raises if it cannot be read."""
    import urllib.request
    from ..common.secrets import get_secret
    req = urllib.request.Request("https://api.deepseek.com/user/balance",
                                 headers={"Authorization": f"Bearer {get_secret('DEEPSEEK_API_KEY')}",
                                          "Accept": "application/json"})
    data = json.load(urllib.request.urlopen(req, timeout=30))
    usd = [b for b in data.get("balance_infos", []) if b.get("currency") == "USD"]
    if not usd:
        raise RuntimeError(f"no USD balance in DeepSeek reply: {data}")
    return float(usd[0]["total_balance"])


def sync_deepseek(path: Path = DEFAULT_CONFIG) -> float:
    """Write the live DeepSeek balance into [budget.providers.deepseek] (credits_usd, since = now),
    so the pipeline's budget guard starts from the real balance and counts only later calls."""
    import re
    from datetime import datetime, timezone
    bal = deepseek_balance()
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    text = path.read_text(encoding="utf-8")
    m = re.search(r"(\[budget\.providers\.deepseek\][^\[]*)", text)
    if not m:
        raise RuntimeError("configs/llm.toml has no [budget.providers.deepseek] table")
    block = m.group(1)
    new = re.sub(r"(?m)^credits_usd\s*=\s*[0-9.]+", f"credits_usd = {bal:.2f}", block)
    new = re.sub(r'(?m)^since\s*=\s*"[^"]*"', f'since = "{now}"', new)
    path.write_text(text.replace(block, new), encoding="utf-8", newline="\n")
    return bal


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--since", default=None)
    ap.add_argument("--run", default=None)
    ap.add_argument("--log", type=Path, default=None)
    ap.add_argument("--sync-deepseek", action="store_true",
                    help="read the live DeepSeek balance and set it as the budget from now on")
    args = ap.parse_args(argv)
    if args.sync_deepseek:
        print(f"DeepSeek balance ${sync_deepseek():.2f} written to configs/llm.toml (counting from now)")
        return 0
    print(json.dumps(report(args.log or logs_dir() / "llm_calls.jsonl", args.since, args.run), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
