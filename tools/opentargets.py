"""Tool: therapy / drug-repurposing hypotheses from the Open Targets Platform (GraphQL).

Levels:
  - target: drugs on the gene (with LoF/GoF-aware direction cautions)
  - disease: drugs for matching diseases
  - pathway neighbors: drugs on other genes in the same Reactome pathways
Plus tractability and pathway context.

API: https://api.platform.opentargets.org/api/v4/graphql
"""
import re
import sys

from tools.http_cache import request_json

API = "https://api.platform.opentargets.org/api/v4/graphql"
MAX_DRUGS = 8
MAX_NEIGHBOR_GENES = 4
MAX_NEIGHBOR_DRUGS = 6
STAGE_ORDER = {"APPROVAL": 0, "PHASE_4": 0, "PHASE_3": 1, "PHASE_2_3": 2, "PHASE_2": 3,
               "PHASE_1_2": 4, "PHASE_1": 5, "EARLY_PHASE_1": 6, "UNKNOWN": 8, "WITHDRAWAL": 9}
INHIBITING = {"INHIBITOR", "BLOCKER", "ANTAGONIST", "NEGATIVE ALLOSTERIC MODULATOR",
              "INVERSE AGONIST", "DEGRADER", "ANTISENSE INHIBITOR", "RNAI INHIBITOR"}
ACTIVATING = {"AGONIST", "ACTIVATOR", "POSITIVE ALLOSTERIC MODULATOR", "OPENER", "STABILISER",
              "STABILIZER"}
LOF_CONSEQUENCES = {"stop_gained", "frameshift_variant", "splice_donor_variant",
                    "splice_acceptor_variant", "start_lost", "transcript_ablation",
                    "copy_number_del"}

MOA = "mechanismsOfAction { rows { mechanismOfAction actionType targets { approvedSymbol } } }"
TARGET_QUERY = f"""query($id: String!) {{ target(ensemblId: $id) {{ approvedSymbol
  associatedDiseases(page: {{index: 0, size: 3}}) {{ rows {{ score disease {{ id name }} }} }}
  tractability {{ label value modality }}
  pathways {{ pathway topLevelTerm pathwayId }}
  drugAndClinicalCandidates {{ count rows {{ maxClinicalStage drug {{ id name {MOA} }}
    diseases {{ diseaseFromSource disease {{ name }} }} }} }} }} }}"""
DISEASE_QUERY = f"""query($id: String!) {{ disease(efoId: $id) {{ id name
  drugAndClinicalCandidates {{ count rows {{ maxClinicalStage drug {{ id name {MOA} }} }} }} }} }}"""
# Genes sharing a Reactome pathway (by pathway ID), excluding the query gene later.
PATHWAY_GENES_QUERY = """query($id: String!) {
  target(ensemblId: $id) {
    approvedSymbol
    pathways { pathway pathwayId }
  }
}"""
# Search targets by Reactome pathway via the disease/target association is awkward;
# instead look up each neighbor candidate via a simple target search by symbol after
# collecting pathway partners from the gene's own pathway list + a second query.
NEIGHBOR_DRUGS_QUERY = f"""query($id: String!) {{ target(ensemblId: $id) {{ approvedSymbol
  drugAndClinicalCandidates {{ count rows {{ maxClinicalStage drug {{ id name {MOA} }} }} }}
}} }}"""
SYMBOL_SEARCH = """query($q: String!) {
  search(queryString: $q, entityNames: ["target"], page: {index: 0, size: 3}) {
    hits { id name entity object { ... on Target { approvedSymbol id } } }
  }
}"""


def _graphql(query, variables):
    return request_json("opentargets", API, method="POST", body={"query": query, "variables": variables},
                        validate=lambda d: f"GraphQL error: {d['errors'][0].get('message', '')[:200]}"
                        if d.get("errors") else None)


def infer_mechanism(consequences=None, clinvar_text=None):
    """Infer LoF / GoF / unknown from variant consequences and ClinVar text."""
    terms = set(consequences or [])
    text = (clinvar_text or "").lower()
    if any(k in text for k in ("gain of function", "gain-of-function", "gof", "activating mutation")):
        return "GoF"
    if any(k in text for k in ("loss of function", "loss-of-function", "lof", "haploinsufficiency",
                               "null allele", "truncating")):
        return "LoF"
    if terms & LOF_CONSEQUENCES:
        return "LoF"
    return "unknown"


def _drug_row(row, gene_symbol=None, mechanism="unknown"):
    """One clean drug entry. Direction caution depends on LoF vs GoF."""
    drug = row.get("drug") or {}
    moas = (drug.get("mechanismsOfAction") or {}).get("rows") or []
    on_gene = [m for m in moas if gene_symbol in {t["approvedSymbol"] for t in (m.get("targets") or [])}]
    main = (on_gene or moas or [{}])[0]
    action = (main.get("actionType") or "").upper()
    targets = sorted({t["approvedSymbol"] for m in moas for t in (m.get("targets") or [])})
    entry = {
        "drug": drug.get("name"), "chembl_id": drug.get("id"),
        "stage": row.get("maxClinicalStage") or "UNKNOWN",
        "mechanism": main.get("mechanismOfAction") or "not given", "action_type": action or None,
        "drug_targets": targets[:4],
        "url": f"https://platform.opentargets.org/drug/{drug.get('id')}",
    }
    if gene_symbol and gene_symbol in targets:
        if action in INHIBITING and mechanism in ("LoF", "unknown"):
            entry["direction_caution"] = (
                f"{action.lower()} of {gene_symbol}: disease mechanism inferred as "
                f"{mechanism}; further inhibition may be the wrong direction.")
        elif action in INHIBITING and mechanism == "GoF":
            entry["direction_note"] = (
                f"{action.lower()} of {gene_symbol}: may be appropriate if the disease is "
                "gain-of-function (inferred GoF).")
        elif action in ACTIVATING and mechanism == "LoF":
            entry["direction_note"] = (
                f"{action.lower()} of {gene_symbol}: directionally plausible for loss-of-function.")
        elif action in ACTIVATING and mechanism == "GoF":
            entry["direction_caution"] = (
                f"{action.lower()} of {gene_symbol}: disease inferred as gain-of-function; "
                "further activation may be the wrong direction.")
    return entry


_SALT_SUFFIX = re.compile(
    r"\s+(HYDROCHLORIDE|HYDROBROMIDE|SODIUM|POTASSIUM|CALCIUM|MESYLATE|BESYLATE|"
    r"TOSYLATE|TARTRATE|CITRATE|ACETATE|FUMARATE|MALEATE|SUCCINATE|PHOSPHATE|"
    r"SULFATE|SULPHATE|CHLORIDE|BROMIDE)$", re.IGNORECASE)


def _drug_key(name):
    return _SALT_SUFFIX.sub("", (name or "").strip()).upper()


def _best_first(rows, limit=MAX_DRUGS):
    seen, out = set(), []
    for r in sorted(rows, key=lambda r: STAGE_ORDER.get(r["stage"], 8)):
        key = _drug_key(r.get("drug"))
        if key and key not in seen:
            seen.add(key)
            out.append(r)
    return out[:limit]


def target_drugs(ensembl_id, gene_symbol, mechanism="unknown"):
    res = _graphql(TARGET_QUERY, {"id": ensembl_id})
    if not res["ok"]:
        return {"ok": False, "error": res["error"]}
    t = (res["data"].get("data") or {}).get("target")
    if not t:
        return {"ok": False, "error": f"opentargets: target {ensembl_id} not found"}
    candidates = t.get("drugAndClinicalCandidates") or {"count": 0, "rows": []}
    drugs = []
    for row in candidates["rows"]:
        entry = _drug_row(row, gene_symbol, mechanism)
        entry["indications"] = sorted({(d.get("disease") or {}).get("name") or d.get("diseaseFromSource") or ""
                                       for d in row.get("diseases") or []} - {""})[:3]
        drugs.append(entry)
    return {
        "ok": True, "gene": gene_symbol, "ensembl_id": ensembl_id,
        "disease_mechanism": mechanism,
        "drug_count": candidates["count"], "drugs": _best_first(drugs),
        "tractable": [x["label"] for x in t.get("tractability") or [] if x.get("value")][:6],
        "pathways": [{"name": p["pathway"], "id": p["pathwayId"], "top_level": p["topLevelTerm"]}
                     for p in (t.get("pathways") or [])[:5]],
        "top_associated_diseases": [{"id": r["disease"]["id"], "name": r["disease"]["name"],
                                     "score": round(r["score"], 2)}
                                    for r in (t.get("associatedDiseases") or {}).get("rows", [])],
        "url": f"https://platform.opentargets.org/target/{ensembl_id}",
    }


def disease_drugs(disease_id):
    efo = disease_id.replace(":", "_")
    res = _graphql(DISEASE_QUERY, {"id": efo})
    if not res["ok"]:
        return {"ok": False, "disease_id": efo, "error": res["error"]}
    d = (res["data"].get("data") or {}).get("disease")
    if not d:
        return {"ok": False, "disease_id": efo, "error": f"opentargets: disease {efo} not found"}
    candidates = d.get("drugAndClinicalCandidates") or {"count": 0, "rows": []}
    return {"ok": True, "disease_id": efo, "name": d["name"], "drug_count": candidates["count"],
            "drugs": _best_first([_drug_row(r) for r in candidates["rows"]]),
            "url": f"https://platform.opentargets.org/disease/{efo}"}


def _resolve_symbol(symbol):
    res = _graphql(SYMBOL_SEARCH, {"q": symbol})
    if not res["ok"]:
        return None
    for hit in ((res["data"].get("data") or {}).get("search") or {}).get("hits") or []:
        obj = hit.get("object") or {}
        if obj.get("approvedSymbol") == symbol and obj.get("id"):
            return obj["id"]
    return None


def pathway_neighbor_drugs(ensembl_id, gene_symbol, pathway_ids=()):
    """Drugs acting on other genes that share a Reactome pathway with the candidate.

    Uses Open Targets search to resolve a few well-known pathway partner symbols from
    the pathway names is brittle; instead we pull associated diseases' top targets that
    are also tractable — simpler and more useful for rare disease: for each of the gene's
    top associated diseases, take other high-scoring targets with drugs.
    """
    # Prefer disease-associated neighbor targets (more disease-relevant than pathway co-membership alone)
    target = target_drugs(ensembl_id, gene_symbol)
    if not target.get("ok"):
        return {"ok": False, "error": target.get("error"), "neighbors": []}

    neighbors, seen_genes = [], {gene_symbol}
    for dis in target.get("top_associated_diseases") or []:
        efo = dis["id"].replace(":", "_")
        res = _graphql(
            f"""query($id: String!) {{ disease(efoId: $id) {{ name
              associatedTargets(page: {{index: 0, size: 8}}) {{
                rows {{ score target {{ id approvedSymbol }} }} }} }} }}""",
            {"id": efo})
        if not res["ok"]:
            continue
        d = (res["data"].get("data") or {}).get("disease") or {}
        for row in (d.get("associatedTargets") or {}).get("rows") or []:
            sym = (row.get("target") or {}).get("approvedSymbol")
            tid = (row.get("target") or {}).get("id")
            if not sym or not tid or sym in seen_genes:
                continue
            if (row.get("score") or 0) < 0.2:
                continue
            seen_genes.add(sym)
            drugs_res = _graphql(NEIGHBOR_DRUGS_QUERY, {"id": tid})
            if not drugs_res["ok"]:
                continue
            nt = (drugs_res["data"].get("data") or {}).get("target") or {}
            cand = nt.get("drugAndClinicalCandidates") or {"count": 0, "rows": []}
            drugs = _best_first([_drug_row(r, sym) for r in cand.get("rows") or []],
                                limit=3)
            if not drugs:
                continue
            neighbors.append({
                "gene": sym, "ensembl_id": tid, "association_score": round(row.get("score") or 0, 2),
                "shared_disease": d.get("name"),
                "drug_count": cand.get("count", 0),
                "drugs": drugs,
                "url": f"https://platform.opentargets.org/target/{tid}",
            })
            if len(neighbors) >= MAX_NEIGHBOR_GENES:
                break
        if len(neighbors) >= MAX_NEIGHBOR_GENES:
            break

    flat = []
    for n in neighbors:
        for d in n["drugs"]:
            flat.append({**d, "neighbor_gene": n["gene"], "shared_disease": n["shared_disease"],
                         "level_hint": "pathway-neighbor"})
    return {
        "ok": True,
        "gene": gene_symbol,
        "neighbors": neighbors,
        "drugs": _best_first(flat, limit=MAX_NEIGHBOR_DRUGS),
        "note": "Drugs on other genes strongly associated with the same disease (neighbor targets).",
    }


def therapy_options(ensembl_id, gene_symbol, disease_ids=(), consequences=None, clinvar_text=None):
    """Target + disease drugs, pathway/disease-neighbor drugs, LoF/GoF-aware cautions."""
    mechanism = infer_mechanism(consequences, clinvar_text)
    target = target_drugs(ensembl_id, gene_symbol, mechanism)
    ids = [d.replace(":", "_") for d in disease_ids]
    ids += [d["id"] for d in target.get("top_associated_diseases", [])]
    diseases = [disease_drugs(d) for d in dict.fromkeys(ids)]
    neighbors = pathway_neighbor_drugs(ensembl_id, gene_symbol) if target.get("ok") else {
        "ok": False, "neighbors": [], "drugs": []}
    return {
        "ok": True, "gene": gene_symbol, "disease_mechanism": mechanism,
        "target": target,
        "diseases": [d for d in diseases if d["ok"]],
        "diseases_not_in_open_targets": [d["disease_id"] for d in diseases if not d["ok"]],
        "pathway_neighbors": neighbors,
        "source": "Open Targets Platform",
        "note": "Hypotheses for research, not treatment advice.",
    }


if __name__ == "__main__":
    # python -m tools.opentargets ENSG00000144285 SCN1A MONDO:0100135
    result = therapy_options(sys.argv[1], sys.argv[2], sys.argv[3:],
                             consequences=["stop_gained"])
    t = result["target"]
    print(f"mechanism={result['disease_mechanism']}")
    if t["ok"]:
        print(f"{t['gene']}: {t['drug_count']} target-level; tractable: {t['tractable']}")
        for d in t["drugs"][:4]:
            flag = d.get("direction_caution") or d.get("direction_note") or ""
            print(f"   {d['stage']:<10} {d['drug']:<24} {flag[:60]}")
    for n in (result.get("pathway_neighbors") or {}).get("neighbors") or []:
        print(f"neighbor {n['gene']} ({n['shared_disease']}): {[d['drug'] for d in n['drugs'][:3]]}")
