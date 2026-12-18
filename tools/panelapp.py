"""Genomics England PanelApp: phenotype-relevant gene panels as a soft prior.

The /panels/?search= endpoint currently ignores the search term and returns the
full catalogue, so we download the panel directory (cached), match panel names
to phenotype keywords client-side, then fetch green/amber genes for the best hits.

API: https://panelapp.genomicsengland.co.uk/api/v1/
"""
import re
import sys
from urllib.parse import parse_qs, urlparse

from tools.http_cache import request_json

API = "https://panelapp.genomicsengland.co.uk/api/v1"
MAX_PANELS = 3
MAX_QUERY_TERMS = 8
STOP = {"the", "and", "with", "from", "that", "this", "patient", "female", "male",
        "year", "years", "old", "age", "onset", "clinical", "features", "syndrome",
        "disease", "disorder", "type", "history", "examination", "last", "explicitly",
        "absent", "sex"}
# Expand rare-disease names to PanelApp panel-name keywords (catalogue has no free-text search).
ALIASES = {
    "dravet": ["epilepsy", "epileptic"],
    "rett": ["neurodevelopmental", "intellectual"],
    "kabuki": ["intellectual", "neurodevelopmental"],
    "sotos": ["overgrowth", "intellectual"],
    "noonan": ["rasopathy", "noonan"],
    "leopard": ["rasopathy", "noonan"],
    "charge": ["charge", "coloboma"],
    "duchenne": ["muscular dystrophy", "dystrophy"],
    "becker": ["muscular dystrophy", "dystrophy"],
    "pompe": ["metabolic", "glycogen", "myopathy"],
    "wilson": ["metabolic", "copper"],
    "gaucher": ["metabolic", "lysosomal", "storage"],
    "niemann": ["metabolic", "lysosomal", "storage"],
    "stickler": ["skeletal", "connective", "cleft"],
    "marfan": ["aortopathy", "connective"],
    "tuberous": ["tuberous sclerosis", "mator"],
    "neurofibromatosis": ["neurofibromatosis", "rasopathy"],
    "wiskott": ["immunodeficiency", "primary immunodeficiency"],
    "hypochondroplasia": ["skeletal", "skeletal dysplasia"],
    "achondroplasia": ["skeletal", "skeletal dysplasia"],
    "febrile": ["epilepsy", "seizure"],
    "myoclonic": ["epilepsy", "seizure"],
    "seizure": ["epilepsy", "seizure"],
    "seizures": ["epilepsy", "seizure"],
    "ataxia": ["ataxia", "cerebellar"],
}


def _get(path, params=None):
    return request_json("panelapp", f"{API}{path}", params=params or {})


def _query_terms(phenotype=None, hpo_names=None):
    """Multi-word disease-like phrases first; avoid age/sex boilerplate."""
    terms = []
    if phenotype:
        cleaned = re.sub(
            r"(?i)\b(sex|age at last examination|onset|clinical features|explicitly absent)\s*:\s*",
            " ; ", phenotype)
        for chunk in re.split(r"[;\n,]", cleaned):
            chunk = re.sub(r"[^a-zA-Z0-9 \-]", " ", chunk)
            chunk = re.sub(r"\s+", " ", chunk).strip(" -")
            if 6 <= len(chunk) <= 60 and chunk.lower() not in STOP:
                # skip chunks that are only age/numbers
                if re.fullmatch(r"[\d\s\-]+", chunk):
                    continue
                if re.search(r"(?i)\b(year|month|week|day|age|female|male)\b", chunk) and len(chunk) < 20:
                    continue
                terms.append(chunk)
    for name in hpo_names or []:
        clean = re.sub(r"[^a-zA-Z0-9 \-]", " ", name).strip()
        if len(clean) >= 5:
            terms.append(clean)
    multi = [t for t in terms if " " in t]
    if len(multi) < 2 and phenotype:
        for w in re.findall(r"[A-Za-z][A-Za-z\-]{4,}", phenotype):
            if w.lower() not in STOP:
                terms.append(w)
    # Alias expansion from distinctive tokens
    expanded = list(terms)
    for t in terms:
        for tok in re.findall(r"[a-z0-9]+", t.lower()):
            for alias in ALIASES.get(tok, []):
                expanded.append(alias)
    seen, out = set(), []
    for t in sorted(expanded, key=lambda x: (0 if " " in x else 1, -len(x))):
        key = t.lower()
        if key not in seen:
            seen.add(key)
            out.append(t)
        if len(out) >= MAX_QUERY_TERMS:
            break
    return out


def list_all_panels():
    """Paginate /panels/ into one cached catalogue [{id, name, n_genes, ...}]."""
    panels, page = [], 1
    while page <= 15:
        res = _get("/panels/", {"page_size": 100, "page": page})
        if not res["ok"]:
            return {"ok": False, "error": res["error"], "panels": panels}
        data = res["data"] or {}
        batch = data.get("results") or []
        for p in batch:
            panels.append({
                "id": p.get("id"),
                "name": p.get("name"),
                "version": p.get("version"),
                "disease_group": p.get("disease_group"),
                "n_genes": p.get("number_of_genes"),
            })
        nxt = data.get("next")
        if not nxt or not batch:
            break
        page = int(parse_qs(urlparse(nxt).query).get("page", [page + 1])[0])
    return {"ok": True, "panels": panels}


def panel_genes(panel_id, confidence=("green", "amber")):
    conf_map = {"green": 3, "amber": 2, "red": 1}
    wanted = {conf_map[c] for c in confidence if c in conf_map}
    res = _get(f"/panels/{panel_id}/")
    if not res["ok"]:
        return {"ok": False, "error": res["error"], "genes": {}}
    panel = res["data"] or {}
    genes = {}
    for g in panel.get("genes") or []:
        try:
            level = int(g.get("confidence_level") or 0)
        except (TypeError, ValueError):
            level = 0
        if level not in wanted:
            continue
        symbol = (g.get("gene_data") or {}).get("gene_symbol") or g.get("gene_symbol")
        if not symbol:
            continue
        label = {3: "green", 2: "amber", 1: "red"}.get(level, str(level))
        genes[symbol] = {
            "confidence": label,
            "panel": panel.get("name"),
            "panel_id": panel_id,
            "url": f"https://panelapp.genomicsengland.co.uk/panels/{panel_id}/",
        }
    return {
        "ok": True, "panel_id": panel_id, "name": panel.get("name"),
        "version": panel.get("version"),
        "url": f"https://panelapp.genomicsengland.co.uk/panels/{panel_id}/",
        "genes": genes,
    }


def _match_score(panel_name, term):
    name = (panel_name or "").lower()
    term_l = term.lower()
    tokens = [t for t in re.findall(r"[a-z0-9]+", term_l) if len(t) >= 4 and t not in STOP]
    if not tokens:
        return -1
    hits = sum(1 for t in tokens if t in name)
    if hits == 0:
        return -1
    score = hits * 25
    if term_l in name:
        score += 60
    # reward disease-word overlap
    for key in ("epilep", "dravet", "seizure", "enceph", "ataxia", "myopath", "retin",
                "cardi", "immunodefic", "skeletal", "neurodeve", "intellectual"):
        if key in term_l and key in name:
            score += 40
    return score


def panels_for_phenotype(phenotype=None, hpo_names=None):
    """Match PanelApp panel names to phenotype keywords; union green/amber genes."""
    queries = _query_terms(phenotype, hpo_names)
    if not queries:
        return {"ok": True, "queries": [], "panels": [], "genes": {},
                "source": "Genomics England PanelApp", "note": "no search terms"}

    catalogue = list_all_panels()
    if not catalogue["ok"]:
        return {"ok": False, "error": catalogue["error"], "queries": queries,
                "panels": [], "genes": {}, "source": "Genomics England PanelApp"}

    ranked = []
    for term in queries:
        for p in catalogue["panels"]:
            score = _match_score(p["name"], term)
            if score < 0:
                continue
            score += max(0, 8 - queries.index(term))
            if " " in term:
                score += 15
            ranked.append((score, {**p, "query": term}))

    # best score per panel id
    best = {}
    for score, p in ranked:
        pid = p["id"]
        if pid not in best or score > best[pid][0]:
            best[pid] = (score, p)
    chosen = [p for _, p in sorted(best.values(), key=lambda x: -x[0])[:MAX_PANELS]]

    genes, panels_detail = {}, []
    for p in chosen:
        detail = panel_genes(p["id"])
        if not detail.get("ok"):
            continue
        panels_detail.append({**p, "url": detail["url"], "n_kept": len(detail["genes"])})
        for symbol, info in detail["genes"].items():
            genes.setdefault(symbol, info)

    return {
        "ok": True, "queries": queries, "panels": panels_detail, "genes": genes,
        "source": "Genomics England PanelApp",
        "note": "Soft prior only: +points if a candidate gene is on a matched panel.",
    }


if __name__ == "__main__":
    pheno = " ".join(sys.argv[1:]) or "Dravet syndrome febrile seizures"
    r = panels_for_phenotype(pheno, hpo_names=["Dravet syndrome"])
    print(f"queries={r['queries']}")
    for p in r["panels"]:
        print(f"  panel {p['id']}: {p['name']} ({p['n_kept']} genes) via '{p['query']}'")
    print(f"union genes: {len(r['genes'])}; SCN1A={('SCN1A' in r['genes'])}")
