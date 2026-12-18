"""The single door to the internet for every tool.

- timeout on every request
- never raises: returns {"ok": False, "error": "..."} instead
- successful answers are saved in .cache/<source>/ and reused,
  so a demo that ran once keeps working without Wi-Fi
"""
import hashlib
import json
from pathlib import Path

import requests

CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache"
HEADERS = {
    "Accept": "application/json",
    "User-Agent": "raredx-agent/0.1 (hackathon research prototype)",
}


def _cache_file(source, method, url, params, body):
    """Identical request -> identical file name."""
    key = json.dumps([method, url, params, body], sort_keys=True)
    return CACHE_DIR / source / (hashlib.sha256(key.encode()).hexdigest()[:24] + ".json")


def _error(source, message):
    return {"ok": False, "error": f"{source}: {message}"}


def _fetch(source, url, method="GET", params=None, body=None, timeout=30, headers=None):
    """One HTTP call; returns (response, None) or (None, error_dict)."""
    try:
        resp = requests.request(method, url, params=params, json=body,
                                headers=headers or HEADERS, timeout=timeout)
    except requests.Timeout:
        return None, _error(source, f"no answer within {timeout}s (timeout)")
    except requests.RequestException as exc:
        return None, _error(source, f"network error ({type(exc).__name__})")
    if resp.status_code == 429:
        return None, _error(source, "rate limited by the server (HTTP 429), try again later")
    return resp, None


def request_json(source, url, method="GET", params=None, body=None, timeout=30, validate=None):
    """Send one request and return parsed JSON.

    source:   short name used for the cache folder and error messages ("vep", "gnomad", ...)
    validate: optional function(data) -> problem string or None. Some APIs (GraphQL)
              answer "200 OK" even when something went wrong; validate catches that,
              and the bad answer is not cached.
    Returns {"ok": True, "data": ..., "cached": bool} or {"ok": False, "error": "..."}.
    """
    cache_file = _cache_file(source, method, url, params, body)
    if cache_file.exists():
        return {"ok": True, "data": json.loads(cache_file.read_text()), "cached": True}

    resp, err = _fetch(source, url, method=method, params=params, body=body, timeout=timeout)
    if err:
        return err

    try:
        data = resp.json()
    except ValueError:
        return _error(source, f"HTTP {resp.status_code}, answer is not JSON: {resp.text[:150]!r}")

    if not resp.ok:
        detail = (data.get("error") or data.get("errors")) if isinstance(data, dict) else data
        return _error(source, f"HTTP {resp.status_code} - {detail}")

    if validate:
        problem = validate(data)
        if problem:
            return _error(source, problem)

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(data))
    return {"ok": True, "data": data, "cached": False}


def request_text(source, url, method="GET", params=None, body=None, timeout=30, accept="application/xml"):
    """Like request_json, but caches and returns the raw response body (XML/text)."""
    cache_file = _cache_file(source, method, url, params, body)
    if cache_file.exists():
        return {"ok": True, "data": cache_file.read_text(), "cached": True}

    headers = {**HEADERS, "Accept": accept}
    resp, err = _fetch(source, url, method=method, params=params, body=body, timeout=timeout,
                       headers=headers)
    if err:
        return err
    if not resp.ok:
        return _error(source, f"HTTP {resp.status_code} - {resp.text[:150]!r}")

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(resp.text)
    return {"ok": True, "data": resp.text, "cached": False}
