"""Tool: phenotype matching with the Human Phenotype Ontology (HPO), via the Monarch Initiative API.

1. map_phenotype(["microcephaly", ...]) -> verified HPO IDs (Monarch search)
2. match_gene("BUB1B", ["HP:0000252", ...]) -> the gene's causal diseases, each with its
   mode of inheritance and a semantic-similarity score against the patient's HPO terms
   (Monarch semsim compare, default metric: ancestor information content, average score)

Why compare per gene instead of searching all diseases: the same disease can exist under
several IDs, so a "rank among all diseases" is noisy; a direct comparison is not.
Measured: max limit 50 on semsim search; ~1-2 s per compare call (cached afterwards).
Docs: https://api-v3.monarchinitiative.org/openapi.json
"""
import sys

from tools.http_cache import request_json

API = "https://api-v3.monarchinitiative.org/v3/api"
MAX_DISEASES_PER_GENE = 5
MAX_DISEASE_TERMS = 150  # keeps the compare URL short


def _get(path, params=None):
    return request_json("monarch", API + path, params=params, timeout=60)


def search_hpo(phrase):
    """Best HPO term for a phrase: exact name/synonym match first, otherwise the top hit."""
    res = _get("/search", {"q": phrase, "category": "biolink:PhenotypicFeature", "limit": 10})
    if not res["ok"]:
        return {"ok": False, "phrase": phrase, "error": res["error"]}
    hits = [i for i in res["data"].get("items", []) if i.get("id", "").startswith("HP:")]
    if not hits:
        return {"ok": True, "phrase": phrase, "id": None, "note": "no HPO term found"}
    wanted = phrase.strip().lower()
    exact = [h for h in hits if h.get("name", "").lower() == wanted
             or wanted in [s.lower() for s in h.get("synonym") or []]]
    best = (exact or hits)[0]
    return {"ok": True, "phrase": phrase, "id": best["id"], "name": best["name"],
            "exact_match": bool(exact),
            "alternatives": [{"id": h["id"], "name": h["name"]} for h in hits[:4] if h is not best]}


def map_phenotype(phrases):
    return [search_hpo(p) for p in phrases]


def _human_gene_id(symbol):
    res = _get("/search", {"q": symbol, "category": "biolink:Gene", "limit": 10})
    if not res["ok"]:
        return None, res["error"]
    for item in res["data"].get("items", []):
        if item.get("symbol") == symbol and item.get("in_taxon_label") == "Homo sapiens":
            return item["id"], None
    return None, f"monarch: no human gene '{symbol}'"


def _disease(disease_id):
    res = _get(f"/entity/{disease_id}")
    if not res["ok"]:
        return None
    d = res["data"]
    return {"id": disease_id, "name": d.get("name"),
            "inheritance": (d.get("inheritance") or {}).get("name"),
            "terms": (d.get("has_phenotype") or [])[:MAX_DISEASE_TERMS],
            "url": f"https://monarchinitiative.org/{disease_id}"}


def _similarity(patient_ids, disease_terms):
    if not disease_terms:
        return None
    res = _get(f"/semsim/compare/{','.join(patient_ids)}/{','.join(disease_terms)}")
    return round(res["data"].get("average_score", 0.0), 2) if res["ok"] else None


def match_gene(symbol, patient_ids):
    """Causal diseases of a gene, best phenotype match first."""
    gene_id, error = _human_gene_id(symbol)
    if not gene_id:
        return {"ok": False, "gene": symbol, "error": error}
    entity = _get(f"/entity/{gene_id}")
    if not entity["ok"]:
        return {"ok": False, "gene": symbol, "error": entity["error"]}
    causal = (entity["data"].get("causes_disease") or [])[:MAX_DISEASES_PER_GENE]

    diseases = []
    for c in causal:
        d = _disease(c["id"])
        if d:
            score = _similarity(patient_ids, d.pop("terms"))
            diseases.append({**d, "similarity": score})
    diseases.sort(key=lambda d: -(d["similarity"] or 0))
    return {"ok": True, "gene": symbol, "gene_id": gene_id, "diseases": diseases,
            "best": diseases[0] if diseases else None,
            "source": "Monarch Initiative (HPO annotations, semsim)"}


def match_genes(symbols, patient_ids):
    return {s: match_gene(s, patient_ids) for s in symbols}


if __name__ == "__main__":
    # python -m tools.phenotype BUB1B,CFTR "microcephaly" "Dandy-Walker malformation" ...
    genes, phrases = sys.argv[1].split(","), sys.argv[2:]
    mapped = map_phenotype(phrases)
    for m in mapped:
        print(f"  '{m['phrase']}' -> {m.get('id')} {m.get('name', m.get('error', ''))}"
              f"{'' if m.get('exact_match') else '  (closest, not exact)'}")
    ids = [m["id"] for m in mapped if m.get("id")]
    for gene, r in match_genes(genes, ids).items():
        if not r["ok"]:
            print(f"{gene}: ERROR {r['error']}")
            continue
        print(f"{gene} ({r['gene_id']}):")
        for d in r["diseases"]:
            print(f"   similarity {d['similarity']}  {d['name']}  [{d['inheritance']}]")
