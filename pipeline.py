"""Deterministic triage: the fast, LLM-free part of the analysis.

patient file -> VEP (every variant) -> keep protein-affecting candidates
-> optional CNV BED (Ensembl overlap) -> gnomAD + ClinVar (SNV candidates)
-> phenotype match (HPO) + PanelApp prior -> rank genes

A whole VCF becomes a short, explained candidate list that the agent can reason
about. Only candidates go to gnomAD/ClinVar/Monarch, which keeps big files fast.
"""
from scoring import QUALIFYING_POINTS, phenotype_evidence, rank_genes, score_cnv, score_variant
from tools.clinvar import lookup_variants
from tools.cnv import annotate_cnvs
from tools.gnomad import get_frequencies, get_gene_constraints
from tools.panelapp import panels_for_phenotype
from tools.phenotype import match_genes
from tools.vep import annotate_variants

CANDIDATE_IMPACTS = {"HIGH", "MODERATE"}
SPLICE_TERMS = {"splice_region_variant", "splice_donor_5th_base_variant",
                "splice_donor_region_variant", "splice_polypyrimidine_tract_variant"}
MAX_GENES_FOR_PHENOTYPE = 10  # each gene costs a few Monarch calls


def is_candidate(vep):
    """Worth a closer look: changes the protein, or sits close to a splice site."""
    if not vep["ok"] or not vep.get("variant_id"):
        return False
    return vep["impact"] in CANDIDATE_IMPACTS or bool(SPLICE_TERMS & set(vep["consequences"] or []))


def triage(parsed, hpo_ids=None, cnv_events=None, phenotype_text=None, hpo_names=None):
    """parsed: output of tools.vcf; hpo_ids: patient HPO terms (optional).

    cnv_events: optional list of pre-called CNV dicts (from tools.cnv.parse_cnv_text).
    phenotype_text / hpo_names: used to query PanelApp for a soft gene prior.
    Returns counts, ranked genes and every raw tool result.
    """
    variants = parsed["variants"]
    vep = annotate_variants([v["variant"] for v in variants])
    candidates = [(v, a) for v, a in zip(variants, vep) if is_candidate(a)]

    ids = [a["variant_id"] for _, a in candidates]
    gnomad = dict(zip(ids, get_frequencies(ids))) if ids else {}
    clinvar = dict(zip(ids, lookup_variants([a for _, a in candidates]))) if candidates else {}
    gene_symbols = list(dict.fromkeys(a.get("gene_symbol") for _, a in candidates if a.get("gene_symbol")))
    constraints = {}
    if gene_symbols:
        for sym, c in zip(gene_symbols, get_gene_constraints(gene_symbols)):
            constraints[sym] = c

    scored, raw = [], {}
    for v, a in candidates:
        vid = a["variant_id"]
        gene = a.get("gene_symbol")
        scored.append(score_variant(a, gnomad[vid], clinvar[vid], v["zygosity"],
                                    segregation=v.get("segregation"),
                                    constraint=constraints.get(gene)))
        raw[vid] = {"input": v, "vep": a, "gnomad": gnomad[vid], "clinvar": clinvar[vid],
                    "constraint": constraints.get(gene)}

    cnv_annotated = []
    if cnv_events:
        cnv_annotated = annotate_cnvs(cnv_events)
        for event in cnv_annotated:
            for s in score_cnv(event, event.get("genes") or []):
                scored.append(s)
                raw[s["variant_id"]] = {"input": event, "cnv": event, "vep": None,
                                        "gnomad": None, "clinvar": None}

    matches = {}
    if hpo_ids:
        best_by_gene = {}
        for s in scored:
            if s["gene"] and s["points"] >= QUALIFYING_POINTS:
                best_by_gene[s["gene"]] = max(best_by_gene.get(s["gene"], -99), s["points"])
        genes = sorted(best_by_gene, key=lambda g: -best_by_gene[g])[:MAX_GENES_FOR_PHENOTYPE]
        matches = match_genes(genes, hpo_ids)

    panel = {"ok": True, "genes": {}, "panels": [], "queries": []}
    if phenotype_text or hpo_names:
        panel = panels_for_phenotype(phenotype_text, hpo_names)

    warnings = list(parsed.get("warnings") or [])
    if parsed.get("trio"):
        warnings.append(f"Trio segregation applied for samples {parsed['trio']}.")

    return {
        "counts": {
            "variants_in_file": len(variants),
            "skipped_while_reading": parsed.get("skipped", {}),
            "annotated": sum(a["ok"] for a in vep),
            "annotation_failed": sum(not a["ok"] for a in vep),
            "candidates": len(candidates),
            "cnv_events": len(cnv_annotated),
            "cnv_gene_hits": sum(len(e.get("genes") or []) for e in cnv_annotated),
            "panel_genes": len(panel.get("genes") or {}),
        },
        "warnings": warnings,
        "failed_annotation": [{"input": a["input"], "error": a["error"]} for a in vep if not a["ok"]],
        "hpo_ids": hpo_ids or [],
        "phenotype_matches": matches,
        "panelapp": panel,
        "cnv": cnv_annotated,
        "trio": parsed.get("trio"),
        "genes": rank_genes(scored, phenotype_evidence(matches), panel.get("genes") or {}),
        "scored": {s["variant_id"]: s for s in scored},
        "raw": raw,
    }
