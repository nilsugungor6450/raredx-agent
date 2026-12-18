"""Shared door to NCBI E-utilities (used by ClinVar and PubMed tools).

NCBI allows 3 requests/second without an API key, counted across ALL E-utilities calls,
so the two tools must share one throttle instead of keeping separate timers.
"""
import time

from tools.http_cache import request_json, request_text

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
SECONDS_BETWEEN_CALLS = 0.4

_last_network_call = 0.0


def _throttle(res):
    global _last_network_call
    if not res.get("cached"):
        _last_network_call = time.time()
    return res


def eutils(source, endpoint, params):
    """GET one E-utilities endpoint as JSON. source = cache folder name ("clinvar", "pubmed")."""
    time.sleep(max(0.0, SECONDS_BETWEEN_CALLS - (time.time() - _last_network_call)))
    return _throttle(request_json(
        source, EUTILS + endpoint,
        params={"retmode": "json", "tool": "raredx-agent", **params},
        validate=lambda d: d.get("error") or d.get("esearchresult", {}).get("ERROR")))


def eutils_text(source, endpoint, params, retmode="xml"):
    """GET one E-utilities endpoint as raw text/XML (needed for PubMed abstracts)."""
    time.sleep(max(0.0, SECONDS_BETWEEN_CALLS - (time.time() - _last_network_call)))
    return _throttle(request_text(
        source, EUTILS + endpoint,
        params={"retmode": retmode, "tool": "raredx-agent", **params}))
