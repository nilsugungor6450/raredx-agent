"""Deterministic triage: the fast, LLM-free part of the analysis.

patient file -> VEP (every variant) -> keep protein-affecting candidates
-> gnomAD + ClinVar (candidates only) -> score variants
-> phenotype match (HPO, only genes with a qualifying variant) -> rank genes

A whole VCF becomes a short, explained candidate list that the agent can reason
about. Only candidates go to gnomAD/ClinVar/Monarch, which keeps big files fast.
"""
from scoring import QUALIFYING_POINTS, phenotype_evidence, rank_genes, score_variant
from tools.clinvar import lookup_variants
from tools.gnomad import get_frequencies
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


def triage(parsed, hpo_ids=None):
    """parsed: output of tools.vcf; hpo_ids: patient HPO terms (optional).
    Returns counts, ranked genes and every raw tool result."""
    variants = parsed["variants"]
    vep = annotate_variants([v["variant"] for v in variants])
    candidates = [(v, a) for v, a in zip(variants, vep) if is_candidate(a)]

    ids = [a["variant_id"] for _, a in candidates]
    gnomad = dict(zip(ids, get_frequencies(ids)))
    clinvar = dict(zip(ids, lookup_variants([a for _, a in candidates])))

    scored, raw = [], {}
    for v, a in candidates:
        vid = a["variant_id"]
        scored.append(score_variant(a, gnomad[vid], clinvar[vid], v["zygosity"]))
        raw[vid] = {"input": v, "vep": a, "gnomad": gnomad[vid], "clinvar": clinvar[vid]}

    matches = {}
    if hpo_ids:
        best_by_gene = {}
        for s in scored:
            if s["gene"] and s["points"] >= QUALIFYING_POINTS:
                best_by_gene[s["gene"]] = max(best_by_gene.get(s["gene"], -99), s["points"])
        genes = sorted(best_by_gene, key=lambda g: -best_by_gene[g])[:MAX_GENES_FOR_PHENOTYPE]
        matches = match_genes(genes, hpo_ids)

    return {
        "counts": {
            "variants_in_file": len(variants),
            "skipped_while_reading": parsed.get("skipped", {}),
            "annotated": sum(a["ok"] for a in vep),
            "annotation_failed": sum(not a["ok"] for a in vep),
            "candidates": len(candidates),
        },
        "warnings": parsed.get("warnings", []),
        "failed_annotation": [{"input": a["input"], "error": a["error"]} for a in vep if not a["ok"]],
        "hpo_ids": hpo_ids or [],
        "phenotype_matches": matches,
        "genes": rank_genes(scored, phenotype_evidence(matches)),
        "scored": {s["variant_id"]: s for s in scored},
        "raw": raw,
    }
