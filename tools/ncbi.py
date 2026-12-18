"""Shared door to NCBI E-utilities (used by ClinVar and PubMed tools).

NCBI allows 3 requests/second without an API key and 10 with one, counted across ALL
E-utilities calls, so the two tools must share one throttle instead of keeping separate timers.

Optional: NCBI_API_KEY in .env (or Streamlit Secrets). The key is free: NCBI account ->
Account settings -> API Key Management. Without it everything still works, only slower.
"""
import os
import time
from pathlib import Path

from dotenv import load_dotenv

from tools.http_cache import request_json

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
SECONDS_BETWEEN_CALLS = 0.4            # no key: 3 requests/second
SECONDS_BETWEEN_CALLS_WITH_KEY = 0.11  # with key: 10 requests/second, small safety margin

_last_network_call = 0.0


def api_key():
    """NCBI_API_KEY from the environment, or "" when it is not set."""
    return os.environ.get("NCBI_API_KEY", "").strip()


def eutils(source, endpoint, params):
    """GET one E-utilities endpoint. source = cache folder name ("clinvar", "pubmed")."""
    global _last_network_call
    key = api_key()
    gap = SECONDS_BETWEEN_CALLS_WITH_KEY if key else SECONDS_BETWEEN_CALLS
    time.sleep(max(0.0, gap - (time.time() - _last_network_call)))
    res = request_json(source, EUTILS + endpoint,
                       params={"retmode": "json", "tool": "raredx-agent", **params},
                       secret_params={"api_key": key} if key else None,
                       validate=lambda d: d.get("error") or d.get("esearchresult", {}).get("ERROR"))
    if not res.get("cached"):
        _last_network_call = time.time()
    return res
