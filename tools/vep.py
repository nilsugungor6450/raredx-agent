"""Tool: annotate variants with Ensembl VEP (REST API, GRCh38).

Accepts, mixed in one call:
  - HGVS        "NM_001211.6:c.580C>T", "15:g.40176672C>T"
  - variant ID  "15-40176672-C-T" (see tools/variants.py)
Returns one clean dict per variant: gene, consequence, impact, protein change, UniProt ID.

Docs: https://rest.ensembl.org/documentation/info/vep_hgvs_post
      https://rest.ensembl.org/documentation/info/vep_region_post
Measured behaviour: max 200 variants per POST; unparseable inputs are silently
dropped from a batch; a single bad input gives HTTP 400 with {"error": ...}.
"""
import json
import sys

from tools.http_cache import request_json
from tools.variants import normalize_variant_id

ENDPOINTS = {  # name -> (url, JSON key for the list of inputs)
    "hgvs": ("https://rest.ensembl.org/vep/human/hgvs", "hgvs_notations"),
    "region": ("https://rest.ensembl.org/vep/human/region", "variants"),
}
PARAMS = {
    "canonical": 1,   # mark the Ensembl canonical transcript
    "mane": 1,        # mark MANE Select, the clinical reference transcript
    "uniprot": 1,     # add UniProt/SwissProt protein IDs
    "hgvs": 1,        # add HGVS c. and p. notation
    "vcf_string": 1,  # add our common variant ID "chrom-pos-ref-alt"
    "numbers": 1,     # exon / intron numbers (needed for PVS1 last-exon / NMD heuristic)
}
BATCH_SIZE = 200
TIMEOUT = 120  # seconds; a 200-variant batch can be slow
IMPACT_ORDER = {"HIGH": 3, "MODERATE": 2, "LOW": 1, "MODIFIER": 0}


def _vep_input(variant):
    """Which endpoint to use, and the exact string to send to it."""
    variant_id = normalize_variant_id(variant)
    if variant_id:
        chrom, pos, ref, alt = variant_id.split("-")
        return "region", f"{chrom} {pos} . {ref} {alt} . . ."  # one VCF line
    return "hgvs", variant.strip()


def _main_transcript(transcripts):
    """Prefer MANE Select (clinical reference), then Ensembl canonical, then impact.

    Scoring (PVS1) trusts MANE when present; non-MANE picks are flagged downstream.
    """
    return max(
        transcripts,
        key=lambda t: (
            2 if t.get("mane_select") else 0,
            1 if t.get("canonical") else 0,
            IMPACT_ORDER.get(t.get("impact"), 0),
            # stable tie-break: prefer protein_coding
            1 if t.get("biotype") == "protein_coding" else 0,
        ),
        default={},
    )


def _clean(raw, variant, cached):
    """Keep only what the agent needs from one raw VEP result."""
    t = _main_transcript(raw.get("transcript_consequences", []))
    rsids = [c["id"] for c in raw.get("colocated_variants", []) if c.get("id", "").startswith("rs")]
    uniprot = (t.get("swissprot") or [""])[0].split(".")[0]  # "O60566.231" -> "O60566"
    # MANE Select ENST and NM transcripts are identical, so the c. notation carries over:
    # "ENST00000287598.11:c.580C>T" -> "NM_001211.6:c.580C>T" (the notation ClinVar uses)
    hgvs_refseq = None
    if t.get("mane_select") and t.get("hgvsc"):
        hgvs_refseq = f"{t['mane_select']}:{t['hgvsc'].split(':', 1)[1]}"
    return {
        "ok": True,
        "input": variant,
        "variant_id": raw.get("vcf_string"),
        "rsid": rsids[0] if rsids else None,
        "gene_symbol": t.get("gene_symbol"),
        "gene_id": t.get("gene_id"),
        "transcript": t.get("transcript_id"),
        "mane_select": t.get("mane_select"),
        "canonical": bool(t.get("canonical")),
        "biotype": t.get("biotype"),
        "exon": t.get("exon"),
        "intron": t.get("intron"),
        "cds_start": t.get("cds_start"),
        "cds_end": t.get("cds_end"),
        "hgvsc": t.get("hgvsc"),
        "hgvs_refseq": hgvs_refseq,
        "hgvsp": t.get("hgvsp"),
        "consequences": t.get("consequence_terms") or [raw.get("most_severe_consequence")],
        "impact": t.get("impact"),
        "protein_position": t.get("protein_start"),
        "amino_acids": t.get("amino_acids"),
        "uniprot_id": uniprot or None,
        "source": "Ensembl VEP REST (GRCh38)",
        "cached": cached,
    }


def _annotate_batch(endpoint, variants):
    """One POST for up to 200 variants that share an endpoint. Returns {variant: result}."""
    url, list_key = ENDPOINTS[endpoint]
    sent = {_vep_input(v)[1]: v for v in variants}  # VEP echoes the sent string as "input"
    res = request_json("vep", url, method="POST", params=PARAMS,
                       body={list_key: list(sent)}, timeout=TIMEOUT)
    if not res["ok"]:
        return {v: {"ok": False, "input": v, "error": res["error"]} for v in variants}

    results = {}
    for raw in res["data"]:
        variant = sent.get(raw.get("input"))
        if variant is not None:
            results[variant] = _clean(raw, variant, res["cached"])
    for v in variants:  # inputs VEP dropped without a word
        results.setdefault(v, {"ok": False, "input": v,
                               "error": "vep: no annotation returned (invalid or unknown variant)"})
    return results


def annotate_variants(variants):
    """Annotate many variants. Returns one dict per input, in the same order."""
    variants = [v.strip() for v in variants]
    unique = list(dict.fromkeys(variants))
    results = {}
    for endpoint in ENDPOINTS:
        todo = [v for v in unique if _vep_input(v)[0] == endpoint]
        for start in range(0, len(todo), BATCH_SIZE):
            results.update(_annotate_batch(endpoint, todo[start:start + BATCH_SIZE]))
    return [results[v] for v in variants]


def annotate_variant(variant):
    """Annotate one variant. This is the function the agent will call."""
    return annotate_variants([variant])[0]


if __name__ == "__main__":
    # python -m tools.vep "NM_001211.6:c.580C>T" ["15-40176672-C-T" ...]
    inputs = sys.argv[1:] or ["NM_001211.6:c.580C>T"]
    if len(inputs) == 1:
        print(json.dumps(annotate_variant(inputs[0]), indent=2))
    else:
        for r in annotate_variants(inputs):
            if r["ok"]:
                print(f"OK   {r['input']:<24} {r['gene_symbol']}  {r['impact']}  "
                      f"{','.join(r['consequences'])}  {r['hgvsp']}  id={r['variant_id']}")
            else:
                print(f"ERR  {r['input']:<24} {r['error']}")
