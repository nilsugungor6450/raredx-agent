"""Thin client for Grok: xAI Responses API through the OpenAI SDK, with a disk cache.

Settings come from .env (never hardcoded):
  XAI_API_KEY, XAI_BASE_URL (default https://api.grok.com/v1), XAI_MODEL (default grok-4.7)
Docs: https://docs.grok.com/developers/tools/function-calling.md

Cost control:
  - every answer is cached in .cache/llm/: re-running the same case costs nothing
  - the request is stateless (we send the whole history, store=False), so the
    cache key is simply a hash of model + input + tools
  - each call reports its token usage and an estimated price
"""
import hashlib
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import (APIConnectionError, APITimeoutError, InternalServerError, OpenAI, OpenAIError,
                    RateLimitError)

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
CACHE_DIR = ROOT / ".cache" / "llm"
TRANSIENT = (APIConnectionError, APITimeoutError, RateLimitError, InternalServerError)
RETRY_WAIT = 5  # seconds

# USD per 1M tokens (input, output), from docs.grok.com/developers/models (checked 2026-12-18)
PRICES = {
    "grok-4.7": (2.00, 6.00),
    "grok-4.6": (2.00, 6.00),
    "grok-4.5": (2.00, 6.00),
    "grok-4.3": (1.25, 2.50),
    "grok-4.20-0309-non-reasoning": (1.25, 2.50),
    "grok-4.20-0309-reasoning": (1.25, 2.50),
}


def current_model():
    return os.environ.get("XAI_MODEL", "grok-4.7")


def _client():
    return OpenAI(api_key=os.environ.get("XAI_API_KEY"),
                  base_url=os.environ.get("XAI_BASE_URL", "https://api.grok.com/v1"),
                  timeout=120)


def estimate_cost(model, usage):
    price_in, price_out = PRICES.get(model, (2.00, 6.00))
    return (usage.get("input_tokens", 0) * price_in + usage.get("output_tokens", 0) * price_out) / 1e6


def respond(input_items, tools=None, model=None):
    """One model turn. Returns {"ok", "output": [items as dicts], "usage", "cost_usd", "cached"}
    or {"ok": False, "error": ...}. Never raises."""
    if not os.environ.get("XAI_API_KEY"):
        return {"ok": False, "error": "llm: XAI_API_KEY missing in .env"}
    payload = {"model": model or current_model(), "input": input_items, "store": False}
    if tools:
        payload["tools"] = tools

    key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:32]
    cache_file = CACHE_DIR / f"{key}.json"
    if cache_file.exists():
        saved = json.loads(cache_file.read_text())
        return {**saved, "cached": True, "cost_usd": 0.0}

    for attempt in (1, 2):  # one retry for transient problems (network, timeout, rate limit, 5xx)
        try:
            resp = _client().responses.create(**payload)
            break
        except TRANSIENT as exc:
            if attempt == 2:
                return {"ok": False, "error": f"llm: {type(exc).__name__} (after retry): {str(exc)[:300]}"}
            time.sleep(RETRY_WAIT)
        except OpenAIError as exc:
            return {"ok": False, "error": f"llm: {type(exc).__name__}: {str(exc)[:300]}"}

    usage = resp.usage.model_dump() if resp.usage else {}
    result = {
        "ok": True,
        "model": payload["model"],
        "output": [item.model_dump(exclude_none=True) for item in resp.output],
        "usage": {"input_tokens": usage.get("input_tokens", 0),
                  "output_tokens": usage.get("output_tokens", 0)},
    }
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(result))
    return {**result, "cached": False, "cost_usd": estimate_cost(payload["model"], result["usage"])}


if __name__ == "__main__":
    # Tiny end-to-end check of tool calling (a few hundred tokens, well under $0.001).
    demo_tool = {"type": "function", "name": "get_gene_length",
                 "description": "Return the length of a gene in base pairs.",
                 "parameters": {"type": "object", "properties": {"gene": {"type": "string"}},
                                "required": ["gene"]}}
    first = respond([{"role": "user", "content": "Use the tool to get the length of gene BUB1B."}],
                    tools=[demo_tool])
    print("turn 1:", first.get("error") or [(i["type"], i.get("name"), i.get("arguments")) for i in first["output"]],
          "| usage:", first.get("usage"), f"| ${first.get('cost_usd', 0):.5f}", "| cached:", first.get("cached"))
    call = next((i for i in first.get("output", []) if i["type"] == "function_call"), None)
    if call:
        history = [{"role": "user", "content": "Use the tool to get the length of gene BUB1B."},
                   *first["output"],
                   {"type": "function_call_output", "call_id": call["call_id"],
                    "output": json.dumps({"gene": "BUB1B", "length_bp": "TEST VALUE 12345"})}]
        second = respond(history, tools=[demo_tool])
        text = [c.get("text") for i in second.get("output", []) if i["type"] == "message" for c in i["content"]]
        print("turn 2:", second.get("error") or text, f"| ${second.get('cost_usd', 0):.5f}")
