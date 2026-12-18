"""ClinicalTrials.gov API v2: interventional studies for a gene / disease.

https://clinicaltrials.gov/api/v2/studies — no API key.
Used as a source of trial-suggested repurposing hypotheses (NCT ID required).
"""
import sys

from tools.http_cache import request_json

API = "https://clinicaltrials.gov/api/v2/studies"
MAX_STUDIES = 8


def _study_summary(study):
    proto = study.get("protocolSection") or {}
    ident = proto.get("identificationModule") or {}
    status = proto.get("statusModule") or {}
    design = proto.get("designModule") or {}
    cond = proto.get("conditionsModule") or {}
    arms = proto.get("armsInterventionsModule") or {}
    interventions = []
    for item in arms.get("interventions") or []:
        if (item.get("type") or "").upper() in ("DRUG", "BIOLOGICAL", "COMBINATION_PRODUCT"):
            interventions.append({"name": item.get("name"), "type": item.get("type")})
    nct = ident.get("nctId")
    return {
        "nct_id": nct,
        "title": ident.get("briefTitle"),
        "status": status.get("overallStatus"),
        "phases": design.get("phases") or [],
        "conditions": (cond.get("conditions") or [])[:4],
        "interventions": interventions[:6],
        "url": f"https://clinicaltrials.gov/study/{nct}" if nct else None,
    }


def search_trials(gene=None, disease=None, page_size=MAX_STUDIES):
    """Search interventional drug trials mentioning the gene and/or disease."""
    parts = []
    if disease:
        parts.append(f'"{disease}"')
    if gene:
        parts.append(gene)
    if not parts:
        return {"ok": False, "error": "clinicaltrials: need gene or disease", "studies": []}
    term = " AND ".join(parts) + " AND AREA[StudyType]INTERVENTIONAL"
    res = request_json(
        "clinicaltrials", API,
        params={
            "format": "json",
            "pageSize": page_size,
            "countTotal": "true",
            "query.term": term,
        },
    )
    if not res["ok"]:
        # Fallback: condition-only search
        if disease:
            res = request_json(
                "clinicaltrials", API,
                params={"format": "json", "pageSize": page_size, "countTotal": "true",
                        "query.cond": disease},
            )
        if not res["ok"]:
            return {"ok": False, "error": res["error"], "studies": []}

    data = res["data"] or {}
    studies = [_study_summary(s) for s in data.get("studies") or []]
    # Prefer studies that actually list a drug intervention
    studies = [s for s in studies if s["interventions"]] or studies
    return {
        "ok": True,
        "gene": gene,
        "disease": disease,
        "total_count": data.get("totalCount"),
        "studies": studies[:MAX_STUDIES],
        "source": "ClinicalTrials.gov API v2",
        "note": "Trial listings are research leads, not treatment advice. Cite the NCT ID.",
    }


def known_nct_ids(result):
    return {s["nct_id"] for s in (result or {}).get("studies") or [] if s.get("nct_id")}


def intervention_names(result):
    """Uppercased drug/biological names appearing in returned trials."""
    names = set()
    for s in (result or {}).get("studies") or []:
        for i in s.get("interventions") or []:
            if i.get("name"):
                names.add(i["name"].upper())
    return names


if __name__ == "__main__":
    # python -m tools.clinicaltrials SCN1A "Dravet syndrome"
    gene = sys.argv[1] if len(sys.argv) > 1 else "SCN1A"
    disease = sys.argv[2] if len(sys.argv) > 2 else "Dravet syndrome"
    r = search_trials(gene, disease)
    print(f"total={r.get('total_count')} returned={len(r.get('studies') or [])}")
    for s in r.get("studies") or []:
        drugs = ", ".join(i["name"] for i in s["interventions"][:4])
        print(f"  {s['nct_id']} [{','.join(s['phases']) or '?'}] {s['status']}: {drugs}")
        print(f"    {s['title'][:90]}")
