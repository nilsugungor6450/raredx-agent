"""Tool: therapy / drug-repurposing hypotheses from the Open Targets Platform (GraphQL).

Two levels, because rare-disease genes are often loss-of-function and not druggable:
  - target level:  drugs acting on the gene itself, with their mechanism of action
  - disease level: drugs approved or in trials for the matching disease(s), whatever they target
Plus the gene's tractability and Reactome pathways (context when no drug exists).

Direction check: a drug that INHIBITS the gene is flagged, because if the disease is caused
by loss of function, inhibiting the gene further may be the wrong direction.

API: https://api.platform.opentargets.org/api/v4/graphql  (schema checked: API 26.9;
the old "knownDrugs" field is now "drugAndClinicalCandidates")
"""
import re
import sys

from tools.http_cache import request_json

API = "https://api.platform.opentargets.org/api/v4/graphql"
MAX_DRUGS = 8
STAGE_ORDER = {"APPROVAL": 0, "PHASE_4": 0, "PHASE_3": 1, "PHASE_2_3": 2, "PHASE_2": 3,
               "PHASE_1_2": 4, "PHASE_1": 5, "EARLY_PHASE_1": 6, "UNKNOWN": 8, "WITHDRAWAL": 9}
INHIBITING = {"INHIBITOR", "BLOCKER", "ANTAGONIST", "NEGATIVE ALLOSTERIC MODULATOR",
              "INVERSE AGONIST", "DEGRADER", "ANTISENSE INHIBITOR", "RNAI INHIBITOR"}

MOA = "mechanismsOfAction { rows { mechanismOfAction actionType targets { approvedSymbol } } }"
TARGET_QUERY = f"""query($id: String!) {{ target(ensemblId: $id) {{ approvedSymbol
  associatedDiseases(page: {{index: 0, size: 3}}) {{ rows {{ score disease {{ id name }} }} }}
  tractability {{ label value modality }}
  pathways {{ pathway topLevelTerm pathwayId }}
  drugAndClinicalCandidates {{ count rows {{ maxClinicalStage drug {{ id name {MOA} }}
    diseases {{ diseaseFromSource disease {{ name }} }} }} }} }} }}"""
DISEASE_QUERY = f"""query($id: String!) {{ disease(efoId: $id) {{ id name
  drugAndClinicalCandidates {{ count rows {{ maxClinicalStage drug {{ id name {MOA} }} }} }} }} }}"""


def _graphql(query, variables):
    res = request_json("opentargets", API, method="POST", body={"query": query, "variables": variables},
                       validate=lambda d: f"GraphQL error: {d['errors'][0].get('message', '')[:200]}"
                       if d.get("errors") else None)
    return res


def _drug_row(row, gene_symbol=None):
    """One clean drug entry. Flags drugs that inhibit the candidate gene."""
    drug = row.get("drug") or {}
    moas = (drug.get("mechanismsOfAction") or {}).get("rows") or []
    # A drug can have several mechanisms: show the one acting on the candidate gene, if any.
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
    if gene_symbol and action in INHIBITING and gene_symbol in targets:
        entry["direction_caution"] = (f"{action.lower()} of {gene_symbol}: if the disease is caused by loss "
                                      f"of {gene_symbol} function, inhibiting it further may be the wrong "
                                      "direction (possibly harmful).")
    return entry


_SALT_SUFFIX = re.compile(
    r"\s+(HYDROCHLORIDE|HYDROBROMIDE|SODIUM|POTASSIUM|CALCIUM|MESYLATE|BESYLATE|"
    r"TOSYLATE|TARTRATE|CITRATE|ACETATE|FUMARATE|MALEATE|SUCCINATE|PHOSPHATE|"
    r"SULFATE|SULPHATE|CHLORIDE|BROMIDE)$", re.IGNORECASE)


def _drug_key(name):
    """Collapse salt forms so 'FENFLURAMINE' and 'FENFLURAMINE HYDROCHLORIDE' count once."""
    return _SALT_SUFFIX.sub("", (name or "").strip()).upper()


def _best_first(rows):
    seen, out = set(), []
    for r in sorted(rows, key=lambda r: STAGE_ORDER.get(r["stage"], 8)):
        key = _drug_key(r.get("drug"))
        if key and key not in seen:  # same drug (or salt form) once per list
            seen.add(key)
            out.append(r)
    return out[:MAX_DRUGS]


def target_drugs(ensembl_id, gene_symbol):
    res = _graphql(TARGET_QUERY, {"id": ensembl_id})
    if not res["ok"]:
        return {"ok": False, "error": res["error"]}
    t = (res["data"].get("data") or {}).get("target")
    if not t:
        return {"ok": False, "error": f"opentargets: target {ensembl_id} not found"}
    candidates = t.get("drugAndClinicalCandidates") or {"count": 0, "rows": []}
    drugs = []
    for row in candidates["rows"]:
        entry = _drug_row(row, gene_symbol)
        entry["indications"] = sorted({(d.get("disease") or {}).get("name") or d.get("diseaseFromSource") or ""
                                       for d in row.get("diseases") or []} - {""})[:3]
        drugs.append(entry)
    return {
        "ok": True, "gene": gene_symbol, "ensembl_id": ensembl_id,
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
    """disease_id: MONDO/EFO ID, with ':' (Monarch style) or '_' (Open Targets style)."""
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


def therapy_options(ensembl_id, gene_symbol, disease_ids=()):
    """Everything for one candidate gene: target-level drugs, disease-level drugs, pathways.

    Diseases checked: the phenotype-matched ones (from Monarch) first, then the gene's top
    Open Targets associations. Needed because a specific subtype (e.g. "DEE 6B") may be
    missing in Open Targets while its umbrella disease ("Dravet syndrome") has the drugs.
    """
    target = target_drugs(ensembl_id, gene_symbol)
    ids = [d.replace(":", "_") for d in disease_ids]
    ids += [d["id"] for d in target.get("top_associated_diseases", [])]
    diseases = [disease_drugs(d) for d in dict.fromkeys(ids)]
    return {"ok": True, "gene": gene_symbol, "target": target,
            "diseases": [d for d in diseases if d["ok"]],
            "diseases_not_in_open_targets": [d["disease_id"] for d in diseases if not d["ok"]],
            "source": "Open Targets Platform", "note": "Hypotheses for research, not treatment advice."}


if __name__ == "__main__":
    # python -m tools.opentargets ENSG00000144285 SCN1A MONDO:0100135
    result = therapy_options(sys.argv[1], sys.argv[2], sys.argv[3:])
    t = result["target"]
    if t["ok"]:
        print(f"{t['gene']}: {t['drug_count']} target-level drug rows; tractable: {t['tractable']}")
        print(f"   pathways: {[p['name'] for p in t['pathways']]}")
        for d in t["drugs"][:5]:
            print(f"   {d['stage']:<10} {d['drug']:<24} {d['mechanism']}  {'!! ' + d['direction_caution'] if d.get('direction_caution') else ''}")
    else:
        print("target:", t["error"])
    for dis in result["diseases"]:
        if not dis["ok"]:
            print("disease:", dis["error"])
            continue
        print(f"{dis['name']}: {dis['drug_count']} disease-level drug rows")
        for d in dis["drugs"][:6]:
            print(f"   {d['stage']:<10} {d['drug']:<24} {d['mechanism']} (targets {', '.join(d['drug_targets']) or '-'})")
