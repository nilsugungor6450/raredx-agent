"""Pre-called CNV / SV intervals (BED or TSV) -> genes via Ensembl overlap.

Large structural alleles in a VCF (ALT=<DEL>) are not sent through VEP REST reliably,
so callers upload a simple BED/TSV of already-called events instead.

BED/TSV columns (tab-separated, # comments allowed):
  chrom  start  end  [type]  [id]
type defaults to DEL; start is 0-based (BED) or 1-based if a header says so.
"""
import re
import sys

from tools.http_cache import request_json

ENSEMBL = "https://rest.ensembl.org"
MAX_GENES_PER_EVENT = 20


def parse_cnv_text(text, source="CNV BED"):
    """Parse BED/TSV text into CNV event dicts."""
    events, warnings = [], []
    one_based = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("track ") or line.startswith("browser "):
            if "1-based" in line.lower():
                one_based = True
            continue
        if re.match(r"^(chrom|chr)\b", line, re.I) and "start" in line.lower():
            if "1-based" in line.lower():
                one_based = True
            continue
        cols = re.split(r"[\t ]+", line)
        if len(cols) < 3:
            warnings.append(f"skipped malformed CNV line: {line[:60]}")
            continue
        chrom, start_s, end_s = cols[0], cols[1], cols[2]
        try:
            start, end = int(start_s), int(end_s)
        except ValueError:
            warnings.append(f"skipped non-integer CNV coordinates: {line[:60]}")
            continue
        if not one_based:
            start += 1  # BED is 0-based half-open -> 1-based inclusive start for Ensembl
        if end < start:
            start, end = end, start
        kind = (cols[3] if len(cols) > 3 else "DEL").upper()
        if kind not in ("DEL", "DUP", "CNV"):
            # 4th column might be a name; treat as id and default type DEL
            event_id, kind = kind, "DEL"
        else:
            event_id = cols[4] if len(cols) > 4 else f"{chrom}:{start}-{end}:{kind}"
        chrom = chrom[3:] if chrom.lower().startswith("chr") else chrom
        events.append({
            "id": event_id, "chrom": chrom, "start": start, "end": end,
            "type": kind if kind != "CNV" else "DEL", "source": source,
            "zygosity": None, "segregation": None,
        })
    return {"ok": True, "events": events, "warnings": warnings}


def read_cnv(path):
    try:
        text = open(path, encoding="utf-8").read()
    except (OSError, UnicodeDecodeError) as exc:
        return {"ok": False, "error": f"cnv: cannot read {path} ({type(exc).__name__}: {exc})"}
    return parse_cnv_text(text, source=str(path))


def genes_in_region(chrom, start, end):
    """Ensembl overlap: genes intersecting [start, end] on chrom (GRCh38)."""
    chrom = chrom[3:] if str(chrom).lower().startswith("chr") else str(chrom)
    url = f"{ENSEMBL}/overlap/region/human/{chrom}:{start}-{end}"
    res = request_json("ensembl_overlap", url, params={"feature": "gene", "content-type": "application/json"})
    if not res["ok"]:
        return {"ok": False, "error": res["error"], "genes": []}
    genes, seen = [], set()
    for feat in res["data"] if isinstance(res["data"], list) else []:
        symbol = feat.get("external_name") or feat.get("id")
        if not symbol or symbol in seen:
            continue
        biotype = feat.get("biotype") or ""
        if biotype and biotype != "protein_coding":
            continue
        seen.add(symbol)
        genes.append(symbol)
        if len(genes) >= MAX_GENES_PER_EVENT:
            break
    return {"ok": True, "genes": genes, "cached": res.get("cached")}


def annotate_cnvs(events):
    """Attach overlapping protein-coding genes to each CNV event."""
    out = []
    for event in events:
        hit = genes_in_region(event["chrom"], event["start"], event["end"])
        annotated = {**event, "genes": hit.get("genes") or [], "ok": hit["ok"]}
        if not hit["ok"]:
            annotated["error"] = hit.get("error")
        out.append(annotated)
    return out


if __name__ == "__main__":
    # python -m tools.cnv events.bed
    parsed = read_cnv(sys.argv[1]) if len(sys.argv) > 1 else parse_cnv_text(
        "chr15\t40170000\t40190000\tDEL\ttest_del\n")
    if not parsed["ok"]:
        sys.exit(parsed["error"])
    for e in annotate_cnvs(parsed["events"]):
        print(f"{e['type']} {e['chrom']}:{e['start']}-{e['end']} -> {e.get('genes')}")
