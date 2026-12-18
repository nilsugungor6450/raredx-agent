"""Shared door to NCBI E-utilities (used by ClinVar and PubMed tools).

NCBI allows 3 requests/second without an API key, counted across ALL E-utilities calls,
so the two tools must share one throttle instead of keeping separate timers.
"""
import time

from tools.http_cache import request_json

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
SECONDS_BETWEEN_CALLS = 0.4

_last_network_call = 0.0


def eutils(source, endpoint, params):
    """GET one E-utilities endpoint. source = cache folder name ("clinvar", "pubmed")."""
    global _last_network_call
    time.sleep(max(0.0, SECONDS_BETWEEN_CALLS - (time.time() - _last_network_call)))
    res = request_json(source, EUTILS + endpoint,
                       params={"retmode": "json", "tool": "raredx-agent", **params},
                       validate=lambda d: d.get("error") or d.get("esearchresult", {}).get("ERROR"))
    if not res.get("cached"):
        _last_network_call = time.time()
    return res
