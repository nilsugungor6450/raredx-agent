"""Tool: population allele frequency from gnomAD v4 (GraphQL API, GRCh38).

Input:  variant IDs "15-40176672-C-T" (the "variant_id" that tools.vep returns)
Output: one dict per variant: allele frequency, homozygote count, popmax FAF95,
        in-silico scores (CADD, REVEL, SpliceAI, ...) and a gnomAD browser link.
A variant that gnomAD does not know is NOT an error: "found": False, af = 0.
That is evidence in itself: never seen in ~800,000 people.

API:  https://gnomad.broadinstitute.org/api
Measured behaviour: max 25 variants per query ("query is too expensive" above that);
HTTP 429 after ~8 queries in 25 s; unknown variants come back as null plus a
"Variant not found" error message (the message does not say which variant).
"""
import sys
import time

from tools.http_cache import request_json
from tools.variants import normalize_variant_id

API_URL = "https://gnomad.broadinstitute.org/api"
DATASET = "gnomad_r4"
BATCH_SIZE = 25
SECONDS_BETWEEN_CALLS = 7   # stay under the rate limit
WAIT_AFTER_429 = 60         # then retry once

FREQ = "ac an homozygote_count hemizygote_count filters faf95 { popmax popmax_population }"
FIELDS = f"variant_id joint {{ {FREQ} }} exome {{ {FREQ} }} genome {{ {FREQ} }} in_silico_predictors {{ id value }}"

_last_network_call = 0.0


def _query(variant_ids):
    """One GraphQL query, one alias per variant (v0, v1, ...). IDs travel as variables."""
    declarations = ", ".join(f"$v{i}: String!" for i in range(len(variant_ids)))
    selections = " ".join(f"v{i}: variant(variantId: $v{i}, dataset: {DATASET}) {{ {FIELDS} }}"
                          for i in range(len(variant_ids)))
    variables = {f"v{i}": vid for i, vid in enumerate(variant_ids)}
    return {"query": f"query({declarations}) {{ {selections} }}", "variables": variables}


def _check_errors(data):
    """'Variant not found' is an expected answer; any other GraphQL error is a real failure."""
    unexpected = {e.get("message") for e in data.get("errors", [])} - {"Variant not found"}
    return f"GraphQL error: {sorted(unexpected)}" if unexpected else None


def _post(variant_ids):
    """Send one query, politely spaced from the previous network call; one retry after HTTP 429."""
    global _last_network_call
    for attempt in (1, 2):
        time.sleep(max(0.0, SECONDS_BETWEEN_CALLS - (time.time() - _last_network_call)))
        res = request_json("gnomad", API_URL, method="POST", body=_query(variant_ids),
                           validate=_check_errors)
        if not res.get("cached"):
            _last_network_call = time.time()
        if res["ok"] or "HTTP 429" not in res["error"] or attempt == 2:
            return res
        time.sleep(WAIT_AFTER_429)


def _clean(variant_id, raw):
    """Turn one aliased result into our dict."""
    url = f"https://gnomad.broadinstitute.org/variant/{variant_id}?dataset={DATASET}"
    if raw is None:
        return {"ok": True, "variant_id": variant_id, "found": False, "af": 0.0,
                "allele_count": 0, "homozygotes": 0, "url": url, "source": "gnomAD v4",
                "note": "Not in gnomAD v4: never observed (or the region is poorly covered)."}

    freq = raw.get("joint") or raw.get("exome") or raw.get("genome") or {}
    ac, an = freq.get("ac") or 0, freq.get("an") or 0
    faf = freq.get("faf95") or {}
    scores = {}
    for p in raw.get("in_silico_predictors") or []:
        try:
            scores[p["id"]] = float(p["value"])
        except (TypeError, ValueError):
            pass  # skip non-numeric predictor values
    return {
        "ok": True,
        "variant_id": variant_id,
        "found": True,
        "af": ac / an if an else None,
        "allele_count": ac,
        "allele_number": an,
        "homozygotes": freq.get("homozygote_count"),
        "hemizygotes": freq.get("hemizygote_count"),
        "popmax_faf95": faf.get("popmax"),
        "popmax_population": faf.get("popmax_population"),
        "filters": freq.get("filters") or [],
        "in_silico": scores,
        "url": url,
        "source": "gnomAD v4 (exome + genome)",
    }


def get_frequencies(variant_ids):
    """Frequencies for many variants. Returns one dict per input, in the same order."""
    results = {}
    normalized = {raw: normalize_variant_id(raw) for raw in variant_ids}
    for raw, vid in normalized.items():
        if vid is None:
            results[raw] = {"ok": False, "variant_id": raw,
                            "error": "gnomad: expected a variant ID like 15-40176672-C-T "
                                     "(use the variant_id from VEP)"}

    todo = list(dict.fromkeys(vid for vid in normalized.values() if vid))
    for start in range(0, len(todo), BATCH_SIZE):
        batch = todo[start:start + BATCH_SIZE]
        res = _post(batch)
        answers = (res["data"].get("data") or {}) if res["ok"] else {}
        for i, vid in enumerate(batch):
            results[vid] = (_clean(vid, answers.get(f"v{i}")) if res["ok"]
                            else {"ok": False, "variant_id": vid, "error": res["error"]})

    return [results[normalized[raw] or raw] for raw in variant_ids]


def get_frequency(variant_id):
    """Frequency for one variant. This is the function the agent will call."""
    return get_frequencies([variant_id])[0]


if __name__ == "__main__":
    # python -m tools.gnomad 15-40176672-C-T [15-40202609-G-A ...]
    for r in get_frequencies(sys.argv[1:] or ["15-40176672-C-T"]):
        if not r["ok"]:
            print(f"ERR  {r['variant_id']:<22} {r['error']}")
        elif not r["found"]:
            print(f"OK   {r['variant_id']:<22} not in gnomAD v4 (AF = 0)")
        else:
            s = r["in_silico"]
            print(f"OK   {r['variant_id']:<22} AF={r['af']:.2e}  hom={r['homozygotes']}  "
                  f"popmax_FAF95={r['popmax_faf95']:.2e} ({r['popmax_population']})  "
                  f"CADD={s.get('cadd')}  REVEL={s.get('revel_max')}  filters={r['filters']}")
