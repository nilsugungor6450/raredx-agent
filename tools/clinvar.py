"""Tool: clinical significance from ClinVar (NCBI E-utilities).

Input:  variant ID "15-40176672-C-T", plus (optional, recommended) the RefSeq HGVS
        from VEP ("hgvs_refseq": "NM_001211.6:c.580C>T") so indels can be matched.
Output: the matching ClinVar record (classification, review stars, conditions,
        VCV accession + link), or found=False, plus pathogenic ClinVar variants
        within a few bases (e.g. a different change at the same codon).

How a record is matched to our variant (verified on VCV000006760 / VCV000006768):
  1. canonical SPDI == our position + alleles     (works for SNVs)
  2. record title "NM_x(GENE):c.y" == hgvs_refseq  (works for indels too: HGVS always
     shifts indels to the same position, VCF and SPDI do not)
Docs: https://www.ncbi.nlm.nih.gov/books/NBK25499/
"""
import re
import sys
import time

from tools.http_cache import request_json
from tools.variants import normalize_variant_id

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
SECONDS_BETWEEN_CALLS = 0.4   # NCBI allows 3 requests/second without an API key
WINDOW = 5                    # bases searched on each side of the variant
SEARCH_GROUP = 10             # variants per esearch (OR of position windows)
SUMMARY_BATCH = 50            # record IDs per esummary

STARS = {  # ClinVar review status -> gold stars
    "practice guideline": 4,
    "reviewed by expert panel": 3,
    "criteria provided, multiple submitters, no conflicts": 2,
    "criteria provided, conflicting classifications": 1,
    "criteria provided, single submitter": 1,
}
TITLE_HGVS = re.compile(r"^(N[MR]_\d+\.\d+)\([^)]*\):(\S+)")  # "NM_001211.6(BUB1B):c.580C>T (...)"

_last_network_call = 0.0


def _eutils(endpoint, params):
    """GET one E-utilities endpoint, at most ~3 network calls per second."""
    global _last_network_call
    time.sleep(max(0.0, SECONDS_BETWEEN_CALLS - (time.time() - _last_network_call)))
    res = request_json("clinvar", EUTILS + endpoint,
                       params={"db": "clinvar", "retmode": "json", "tool": "raredx-agent", **params},
                       validate=lambda d: d.get("error") or d.get("esearchresult", {}).get("ERROR"))
    if not res.get("cached"):
        _last_network_call = time.time()
    return res


def _window(variant_id):
    chrom, pos, ref, _alt = variant_id.split("-")
    start = int(pos)
    return chrom, start - WINDOW, start + len(ref) + WINDOW


def _chrom_from_refseq(accession):
    """'NC_000015.10' -> '15', 'NC_000023.11' -> 'X'."""
    number = int(accession.split(".")[0].replace("NC_", "") or 0)
    return {23: "X", 24: "Y", 12920: "MT"}.get(number, str(number))


def _record(uid, raw):
    """Keep what we need from one esummary record."""
    gc = raw.get("germline_classification") or {}
    vs = (raw.get("variation_set") or [{}])[0]
    loc38 = next((l for l in vs.get("variation_loc", []) if l.get("assembly_name") == "GRCh38"), {})
    conditions = []
    for trait in gc.get("trait_set", []):
        name = trait.get("trait_name")
        if not name or name.lower() in ("not provided", "not specified"):
            continue
        xrefs = {x.get("db_source"): x.get("db_id") for x in trait.get("trait_xrefs", [])}
        conditions.append({"name": name, "omim": xrefs.get("OMIM"), "mondo": xrefs.get("MONDO"),
                           "orphanet": xrefs.get("Orphanet")})
    return {
        "clinvar_id": raw.get("accession"),
        "url": f"https://www.ncbi.nlm.nih.gov/clinvar/variation/{uid}/",
        "title": raw.get("title"),
        "classification": gc.get("description"),
        "review_status": gc.get("review_status"),
        "stars": STARS.get(gc.get("review_status"), 0),
        "last_evaluated": (gc.get("last_evaluated") or "")[:10].replace("/", "-") or None,
        "conditions": conditions,
        "submissions": len((raw.get("supporting_submissions") or {}).get("scv", [])),
        "_spdi": vs.get("canonical_spdi"),
        "_chrom": loc38.get("chr"),
        "_start": int(loc38["start"]) if loc38.get("start", "").isdigit() else None,
    }


def _match_reason(record, variant_id, hgvs_refseq):
    """Why this record is our variant, or None if it is a different variant."""
    chrom, pos, ref, alt = variant_id.split("-")
    spdi = (record["_spdi"] or "").split(":")
    if len(spdi) == 4:
        accession, pos0, deleted, inserted = spdi
        if (_chrom_from_refseq(accession) == chrom and int(pos0) + 1 == int(pos)
                and deleted == ref and inserted == alt):
            return "same position and alleles (SPDI)"
    title = TITLE_HGVS.match(record["title"] or "")
    if hgvs_refseq and title and f"{title.group(1)}:{title.group(2)}" == hgvs_refseq:
        return "same HGVS on the MANE transcript"
    return None


def _public(record):
    return {k: v for k, v in record.items() if not k.startswith("_")}


def _fetch_records(variant_ids):
    """All ClinVar records near any of the variants: {uid: record}, or an error string."""
    records = {}
    for g in range(0, len(variant_ids), SEARCH_GROUP):
        windows = [_window(v) for v in variant_ids[g:g + SEARCH_GROUP]]
        term = " OR ".join(f"({c}[CHR] AND {lo}:{hi}[CPOS])" for c, lo, hi in windows)
        found = _eutils("esearch.fcgi", {"term": term, "retmax": 1000})
        if not found["ok"]:
            return found["error"]
        uids = found["data"]["esearchresult"]["idlist"]
        for b in range(0, len(uids), SUMMARY_BATCH):
            summary = _eutils("esummary.fcgi", {"id": ",".join(uids[b:b + SUMMARY_BATCH])})
            if not summary["ok"]:
                return summary["error"]
            result = summary["data"].get("result", {})
            for uid in result.get("uids", []):
                records[uid] = _record(uid, result[uid])
    return records


def lookup_variants(variants):
    """variants: list of {"variant_id": ..., "hgvs_refseq": ... (optional)}.
    Returns one dict per input, in the same order."""
    items = [(normalize_variant_id(v.get("variant_id") or ""), v.get("hgvs_refseq")) for v in variants]
    valid = list(dict.fromkeys(vid for vid, _ in items if vid))
    records = _fetch_records(valid) if valid else {}

    results = []
    for (vid, hgvs), original in zip(items, variants):
        if vid is None:
            results.append({"ok": False, "variant_id": original.get("variant_id"),
                            "error": "clinvar: expected a variant ID like 15-40176672-C-T"})
            continue
        if isinstance(records, str):  # the search itself failed
            results.append({"ok": False, "variant_id": vid, "error": records})
            continue
        chrom, lo, hi = _window(vid)
        nearby = [r for r in records.values()
                  if r["_chrom"] == chrom and r["_start"] is not None and lo <= r["_start"] <= hi]
        matches = [(r, _match_reason(r, vid, hgvs)) for r in nearby]
        matches = sorted([m for m in matches if m[1]], key=lambda m: -m[0]["stars"])
        others = [r for r in nearby if all(r is not m[0] for m in matches)]
        nearby_pathogenic = [
            {"clinvar_id": r["clinvar_id"], "title": r["title"], "classification": r["classification"],
             "stars": r["stars"], "url": r["url"]}
            for r in others
            if "pathogenic" in (r["classification"] or "").lower()
            and "conflicting" not in (r["classification"] or "").lower()
        ][:5]

        result = {"ok": True, "variant_id": vid, "found": bool(matches),
                  "nearby_pathogenic": nearby_pathogenic, "source": "ClinVar (NCBI E-utilities)"}
        if matches:
            best, reason = matches[0]
            result.update(_public(best), match=reason, other_matching_records=len(matches) - 1)
        results.append(result)
    return results


def lookup_variant(variant_id, hgvs_refseq=None):
    """Look up one variant. This is the function the agent will call."""
    return lookup_variants([{"variant_id": variant_id, "hgvs_refseq": hgvs_refseq}])[0]


if __name__ == "__main__":
    # python -m tools.clinvar 15-40176672-C-T ["15-40206281-TT-T|NM_001211.6:c.1833del" ...]
    args = sys.argv[1:] or ["15-40176672-C-T"]
    queries = [dict(zip(("variant_id", "hgvs_refseq"), a.split("|"))) for a in args]
    for r in lookup_variants(queries):
        if not r["ok"]:
            print(f"ERR  {r['variant_id']}: {r['error']}")
            continue
        if r["found"]:
            conditions = "; ".join(c["name"] for c in r["conditions"]) or "-"
            print(f"OK   {r['variant_id']:<20} {r['clinvar_id']}  {r['classification']}  "
                  f"({r['stars']}*)  match: {r['match']}\n     conditions: {conditions}")
        else:
            print(f"OK   {r['variant_id']:<20} not in ClinVar")
        for n in r["nearby_pathogenic"]:
            print(f"     nearby pathogenic: {n['clinvar_id']} {n['title']} ({n['classification']})")
