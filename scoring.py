"""Transparent, ACMG-inspired variant scoring and gene ranking.

Every point comes with a written reason and the data source it came from.

Point scale: Tavtigian et al. 2020 (PMID 32720330): supporting 1, moderate 2,
strong 4, very strong 8; benign evidence counts negative. Categories from its
Table 3: Pathogenic >= 10, Likely pathogenic 6..9, Uncertain 0..5,
Likely benign -1..-6, Benign <= -7.
REVEL thresholds (PP3/BP4): Pejaver et al. 2022 (PMID 36413997), Table 2.
BA1 5% frequency: Richards et al. 2015 ACMG/AMP guideline (PMID 25741868).

This is a research-support ranking, NOT a clinical ACMG classification:
functional assays are not available here, and a ClinVar assertion is used as an
extra signal (ACMG PP5/BP6 were retired). De novo / segregation points are applied
only when a multi-sample trio VCF is provided.

PVS1 uses a simplified ClinGen-style strength ladder (MANE preferred; last-exon /
start_lost / non-constrained gene downgrades; never Very Strong without curated
gene mechanism). SpliceAI PP3/BP4 follow ClinGen SVI Supporting thresholds
(≥0.2 / ≤0.1). Phenotype and inheritance gene-level points are RareDx heuristics
(PP4_heuristic / inheritance_heuristic). Two heterozygous hits are coded
two_hits_unphased. Predicted LoF uses a tighter BS1 AF threshold.
"""
import re

# --- rules, in one place so they can be shown in the UI -----------------------
LOF = {"stop_gained", "frameshift_variant", "splice_donor_variant",
       "splice_acceptor_variant", "start_lost", "transcript_ablation"}
LENGTH_CHANGE = {"inframe_insertion", "inframe_deletion", "stop_lost", "protein_altering_variant"}

RARE_AF = 1e-4         # PM2: absent from gnomAD, or allele frequency below this
BS1_FAF = 0.01         # BS1: popmax FAF95 above this (generic rare-disease threshold)
BS1_FAF_LOF = 0.001    # tighter BS1 when the variant is predicted LoF (severe disease context)
BA1_FAF = 0.05         # BA1: stand-alone benign
BS2_HOMOZYGOTES = 5    # healthy homozygotes argue against a severe recessive disease

REVEL_RULES = [  # (test, code, points)  Pejaver 2022, Table 2
    (lambda s: s >= 0.932, "PP3_Strong", 4),
    (lambda s: s >= 0.773, "PP3_Moderate", 2),
    (lambda s: s >= 0.644, "PP3_Supporting", 1),
    (lambda s: s <= 0.016, "BP4_Strong", -4),  # the table allows Very Strong at <= 0.003; capped here
    (lambda s: s <= 0.183, "BP4_Moderate", -2),
    (lambda s: s <= 0.290, "BP4_Supporting", -1),
]
# ClinGen SVI Splicing Subgroup (PMID 37352813): PP3 at ≥0.2 and BP4 at ≤0.1, Supporting weight
SPLICEAI_PP3 = 0.2
SPLICEAI_BP4 = 0.1
QUALIFYING_POINTS = 2  # a variant must reach this to count as a "hit" for the two-hit rule
TWO_HIT_BONUS = 2
DE_NOVO_POINTS = 4     # PS2 at Strong when both parents are callable non-carriers
PANEL_PRIOR_POINTS = 2  # gene is on a PanelApp green/amber panel matched to the phenotype
CNV_LOF_POINTS = 4      # deletion overlapping a gene (haploinsufficiency candidate)
# gnomAD LoF constraint: oe_lof_upper < 0.35 (or pLI ≥ 0.9) ≈ intolerant
OE_LOF_UPPER_CONSTRAINED = 0.35
# Phenotype and inheritance rules: our own heuristics (not from a publication), tuned to be
# conservative. Similarity = Monarch semsim average score (ancestor information content).
PHENOTYPE_MIN_SIMILARITY = 10.0  # below this the match is too weak to earn points
PHENOTYPE_BEST_MARGIN = 1.0      # within 1.0 of the best candidate gene -> +4
PHENOTYPE_NEAR_MARGIN = 2.5      # within 2.5 of the best candidate gene -> +2
INHERITANCE_PENALTY = -3         # one heterozygous hit in a gene whose matching disease is recessive
PROTEIN_CHANGE = re.compile(r"p\.\(?([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})\)?")  # missense only


def _ev(code, points, reason, source):
    return {"code": code, "points": points, "reason": reason, "source": source}


def category(points):
    if points >= 10:
        return "Pathogenic"
    if points >= 6:
        return "Likely pathogenic"
    if points >= 0:
        return "Uncertain significance"
    if points >= -6:
        return "Likely benign"
    return "Benign"


# --- evidence from each data source ---------------------------------------------
def _exon_index(exon_field):
    """VEP 'exon' looks like '5/8' → (5, 8)."""
    if not exon_field or "/" not in str(exon_field):
        return None, None
    left, right = str(exon_field).split("/", 1)
    try:
        return int(left), int(right)
    except ValueError:
        return None, None


def _pvs1_strength(vep, terms, constraint=None):
    """Simplified ClinGen-style PVS1 strength (never Very Strong without curated mechanism).

    Returns (code, points, reason). Downgrades for start_lost, likely NMD escape (last exon),
    annotation not on MANE Select, and genes that are not LoF-constrained in gnomAD.
    """
    lof_terms = sorted(terms & LOF)
    notes = [f"Predicted LoF ({', '.join(lof_terms)})"]
    points = 4  # Strong ceiling — gene LoF mechanism not curated here

    if terms == {"start_lost"} or (terms & {"start_lost"} and not (terms & (LOF - {"start_lost"}))):
        points = min(points, 2)
        notes.append("start_lost alone: initiation-codon effect is gene-specific → Moderate")

    exon_i, exon_n = _exon_index(vep.get("exon"))
    if (exon_i and exon_n and exon_i == exon_n
            and terms & {"stop_gained", "frameshift_variant", "stop_lost"}):
        points = min(points, 2)
        notes.append(f"last exon ({exon_i}/{exon_n}): NMD escape likely → Moderate")

    if vep.get("mane_select"):
        notes.append(f"MANE Select transcript ({vep['mane_select']})")
    elif vep.get("canonical"):
        points = 2 if points >= 4 else 1
        notes.append("not MANE Select (Ensembl canonical used) → downgraded one level")
    else:
        points = 2 if points >= 4 else 1
        notes.append("MANE/canonical not marked → conservative strength")

    if constraint and constraint.get("ok") and constraint.get("found"):
        oe_u = constraint.get("oe_lof_upper")
        pli = constraint.get("pLI")
        bits = []
        if oe_u is not None:
            bits.append(f"oe_lof_upper={oe_u:.2f}")
        if pli is not None:
            bits.append(f"pLI={pli:g}")
        metric = ", ".join(bits) or "constraint metrics"
        if constraint.get("lof_constrained"):
            notes.append(f"gene LoF-constrained in gnomAD ({metric})")
        else:
            points = 2 if points >= 4 else 1
            notes.append(f"gene not LoF-constrained in gnomAD ({metric}; "
                         f"oe_lof_upper ≥ {OE_LOF_UPPER_CONSTRAINED} and pLI < 0.9) → downgraded")
    elif constraint and constraint.get("ok") and not constraint.get("found"):
        notes.append("gnomAD constraint unavailable for this gene")

    notes.append("not Very Strong: disease LoF mechanism and full ClinGen PVS1 tree not applied")
    code = {4: "PVS1_Strong", 2: "PVS1_Moderate", 1: "PVS1_Supporting"}.get(points, "PVS1_Supporting")
    return code, points, ". ".join(notes) + "."


def _consequence_evidence(vep, constraint=None):
    terms = set(vep.get("consequences") or [])
    if terms & LOF:
        code, points, reason = _pvs1_strength(vep, terms, constraint=constraint)
        src = "Ensembl VEP + gnomAD constraint (PVS1 heuristic)" if constraint else "Ensembl VEP (PVS1 heuristic)"
        return [_ev(code, points, reason, src)]
    if terms & LENGTH_CHANGE:
        return [_ev("PM4", 2, f"Protein length change ({', '.join(sorted(terms & LENGTH_CHANGE))}).",
                    "Ensembl VEP")]
    return []


def _frequency_evidence(gnomad, vep=None):
    if not gnomad or not gnomad.get("ok"):
        return [_ev("note", 0, "gnomAD data unavailable: no frequency evidence applied.", "gnomAD")]
    if not gnomad["found"]:
        return [_ev("PM2_Supporting", 1, "Absent from gnomAD v4 (~800,000 individuals).", gnomad["url"])]

    af, faf = gnomad.get("af") or 0.0, gnomad.get("popmax_faf95") or 0.0
    homozygotes = gnomad.get("homozygotes") or 0
    lof = bool(set((vep or {}).get("consequences") or []) & LOF)
    bs1_cut = BS1_FAF_LOF if lof else BS1_FAF
    evidence = []
    if faf > BA1_FAF:
        evidence.append(_ev("BA1", -8, f"Common: popmax FAF95 {faf:.1%} ({gnomad['popmax_population']}) "
                                       f"is above {BA1_FAF:.0%}.", gnomad["url"]))
    elif faf > bs1_cut:
        context = (f"predicted LoF → tighter BS1 threshold {bs1_cut:.1%}"
                   if lof else f"generic rare-disease threshold {bs1_cut:.0%}")
        evidence.append(_ev("BS1", -4, f"Too frequent for this context: popmax FAF95 {faf:.2%} "
                                       f"({gnomad['popmax_population']}); {context}.",
                            gnomad["url"]))
    elif max(af, faf) < RARE_AF:
        evidence.append(_ev("PM2_Supporting", 1, f"Rare in gnomAD v4: allele frequency {af:.1e}.",
                            gnomad["url"]))
    if homozygotes >= BS2_HOMOZYGOTES:
        evidence.append(_ev("BS2_Moderate", -2, f"{homozygotes} homozygous individuals in gnomAD: "
                                                "argues against a severe recessive disease.", gnomad["url"]))
    if gnomad.get("filters"):
        evidence.append(_ev("note", 0, f"gnomAD quality flags {gnomad['filters']}: "
                                       "frequency may be unreliable.", gnomad["url"]))
    return evidence


def _in_silico_evidence(vep, gnomad):
    if "missense_variant" not in (vep.get("consequences") or []):
        return []
    scores = (gnomad or {}).get("in_silico") or {}
    revel = scores.get("revel_max")
    if revel is None:
        return [_ev("note", 0, "Missense, but no REVEL score available: PP3/BP4 not applied.", "gnomAD v4")]
    for test, code, points in REVEL_RULES:
        if test(revel):
            return [_ev(code, points, f"REVEL {revel:.3f} (thresholds: Pejaver 2022).", "gnomAD v4 (REVEL)")]
    return [_ev("note", 0, f"REVEL {revel:.3f} is in the indeterminate range.", "gnomAD v4 (REVEL)")]


def _same_residue_evidence(vep, clinvar):
    """PM5: a different missense change at the same residue is pathogenic in ClinVar.
    Both changes must be missense: a stop (Ter) at the same residue does not count."""
    if "missense_variant" not in (vep.get("consequences") or []):
        return []
    ours = PROTEIN_CHANGE.search(vep.get("hgvsp") or "")
    if not ours or not clinvar or not clinvar.get("ok"):
        return []
    for other in clinvar.get("nearby_pathogenic", []):
        theirs = PROTEIN_CHANGE.search(other.get("title") or "")
        if (theirs and theirs.group(3) != "Ter"
                and theirs.group(2) == ours.group(2) and theirs.group(3) != ours.group(3)):
            return [_ev("PM5", 2, f"Different missense change at the same residue is "
                                  f"{other['classification']} in ClinVar ({other['clinvar_id']}: "
                                  f"p.{''.join(theirs.groups())}).", other["url"])]
    return []


def _clinvar_evidence(clinvar):
    if not clinvar or not clinvar.get("ok"):
        return [_ev("note", 0, "ClinVar data unavailable.", "ClinVar")]
    if not clinvar["found"]:
        return []
    label = clinvar["classification"] or "no classification"
    stars = clinvar["stars"]
    weight = {0: 1, 1: 2}.get(stars, 4)  # 0 stars -> 1 point, 1 star -> 2, 2+ stars -> 4
    conditions = "; ".join(c["name"] for c in clinvar["conditions"]) or "not specified"
    reason = (f"ClinVar {clinvar['clinvar_id']}: {label} ({stars} star(s), "
              f"{clinvar['review_status']}). Conditions: {conditions}.")
    text = label.lower()
    if "conflicting" in text:
        return [_ev("ClinVar_conflicting", 0, reason, clinvar["url"])]
    if "pathogenic" in text:
        return [_ev("ClinVar_pathogenic", weight, reason, clinvar["url"])]
    if "benign" in text:
        return [_ev("ClinVar_benign", -weight, reason, clinvar["url"])]
    return [_ev("ClinVar_other", 0, reason, clinvar["url"])]


def _spliceai_evidence(vep, gnomad):
    """ClinGen SVI splicing recommendations (PMID 37352813): PP3 ≥0.2, BP4 ≤0.1 at Supporting.

    Skipped when canonical splice donor/acceptor already scored under PVS1 (no double-counting).
    """
    terms = set(vep.get("consequences") or [])
    if terms & {"splice_donor_variant", "splice_acceptor_variant"}:
        return []
    score = ((gnomad or {}).get("in_silico") or {}).get("spliceai_ds_max")
    if score is None:
        return []
    url = (gnomad or {}).get("url") or "gnomAD v4 (SpliceAI)"
    if score >= SPLICEAI_PP3:
        return [_ev("PP3_splice_Supporting", 1,
                    f"SpliceAI max Δ score {score:.2f} ≥ {SPLICEAI_PP3} "
                    f"(ClinGen SVI splicing: PP3 at Supporting).", url)]
    if score <= SPLICEAI_BP4:
        return [_ev("BP4_splice_Supporting", -1,
                    f"SpliceAI max Δ score {score:.2f} ≤ {SPLICEAI_BP4} "
                    f"(ClinGen SVI splicing: BP4 at Supporting).", url)]
    return [_ev("note", 0, f"SpliceAI max Δ score {score:.2f} is indeterminate "
                           f"({SPLICEAI_BP4} < score < {SPLICEAI_PP3}).", url)]


def _segregation_evidence(segregation):
    """Trio segregation from a multi-sample VCF (see tools.vcf)."""
    if not segregation:
        return []
    pattern = segregation.get("pattern")
    mom, dad = segregation.get("mother_gt"), segregation.get("father_gt")
    parents = f"mother {mom or 'no-call'}, father {dad or 'no-call'}"
    if pattern == "de_novo":
        return [_ev("PS2_Strong", DE_NOVO_POINTS,
                    f"De novo in the proband ({parents}): both parents are callable non-carriers. "
                    "Applied at Strong, not Very Strong: maternity/paternity were not confirmed "
                    "with identity markers.",
                    "VCF trio genotypes")]
    if pattern in ("maternal", "paternal"):
        side = "mother" if pattern == "maternal" else "father"
        return [_ev("segregation_inherited", 0,
                    f"Inherited from the {side} ({parents}). Informative for dominant vs recessive "
                    "interpretation at the gene level; no variant points added.",
                    "VCF trio genotypes")]
    if pattern == "both_parents":
        return [_ev("segregation_both_parents", 0,
                    f"Both parents carry the allele ({parents}).",
                    "VCF trio genotypes")]
    return [_ev("segregation_unknown", 0,
                f"Parental genotypes incomplete ({parents}): de novo not called.",
                "VCF trio genotypes")]


def phenotype_evidence(matches):
    """Turn tools.phenotype.match_gene results into phenotype points per gene.

    The gene whose best disease matches the patient best gets +4, genes close behind +2.
    Returns {gene: {"points", "reason", "source", "inheritance", "disease"}}.
    """
    best = {g: m["best"] for g, m in matches.items()
            if m.get("ok") and m.get("best") and m["best"].get("similarity") is not None}
    if not best:
        return {}
    top = max(b["similarity"] for b in best.values())
    out = {}
    for gene, b in best.items():
        gap = top - b["similarity"]
        if b["similarity"] < PHENOTYPE_MIN_SIMILARITY:
            points, verdict = 0, "too weak to score"
        elif gap <= PHENOTYPE_BEST_MARGIN:
            points, verdict = 4, "best match among candidate genes"
        elif gap <= PHENOTYPE_NEAR_MARGIN:
            points, verdict = 2, "close to the best match"
        else:
            points, verdict = 0, "clearly weaker than the best match"
        out[gene] = {
            "points": points,
            "reason": (f"RareDx phenotype heuristic (not ACMG PP4; thresholds "
                       f"min_sim={PHENOTYPE_MIN_SIMILARITY}, best_margin={PHENOTYPE_BEST_MARGIN}, "
                       f"near_margin={PHENOTYPE_NEAR_MARGIN}). "
                       f"Patient vs {b['name']}: similarity {b['similarity']} "
                       f"(best candidate {top}), {verdict}. "
                       f"Inheritance: {b['inheritance'] or 'not given'}."),
            "source": b["url"], "inheritance": b["inheritance"], "disease": b["name"],
        }
    return out


# --- public functions -------------------------------------------------------------
def score_variant(vep, gnomad=None, clinvar=None, zygosity=None, segregation=None, constraint=None):
    """Score one variant from its tool results. Returns points, category and every reason."""
    if not vep or not vep.get("ok"):
        return {"variant_id": (vep or {}).get("input"), "gene": None, "points": None,
                "category": "Not scored", "zygosity": zygosity,
                "evidence": [_ev("note", 0, f"VEP annotation failed: {(vep or {}).get('error')}", "Ensembl VEP")]}

    evidence = (_consequence_evidence(vep, constraint=constraint) + _frequency_evidence(gnomad, vep)
                + _in_silico_evidence(vep, gnomad) + _spliceai_evidence(vep, gnomad)
                + _same_residue_evidence(vep, clinvar) + _clinvar_evidence(clinvar)
                + _segregation_evidence(segregation))
    points = sum(e["points"] for e in evidence)
    return {
        "variant_id": vep["variant_id"],
        "gene": vep["gene_symbol"],
        "hgvs": vep.get("hgvs_refseq") or vep.get("hgvsc"),
        "protein": (vep.get("hgvsp") or "").split(":")[-1] or None,
        "consequences": vep.get("consequences"),
        "zygosity": zygosity,
        "segregation": segregation,
        "points": points,
        "category": category(points),
        "evidence": evidence,
    }


def score_cnv(event, genes):
    """Score a pre-called CNV overlapping one or more genes. Returns one scored 'variant' per gene."""
    scored = []
    for gene in genes:
        evidence = []
        kind = (event.get("type") or "").upper()
        region = f"{event.get('chrom')}:{event.get('start')}-{event.get('end')}"
        if kind == "DEL":
            evidence.append(_ev("CNV_LoF", CNV_LOF_POINTS,
                                f"Deletion {region} overlaps {gene}: candidate loss of function "
                                "(haploinsufficiency not confirmed; gnomAD SV frequency not checked).",
                                event.get("source") or "CNV BED"))
        elif kind == "DUP":
            evidence.append(_ev("CNV_DUP", 0,
                                f"Duplication {region} overlaps {gene}: dosage gain noted, not scored "
                                "(pathogenicity depends on gene and breakpoints).",
                                event.get("source") or "CNV BED"))
        else:
            evidence.append(_ev("CNV_other", 0, f"CNV {kind or 'unknown'} {region} overlaps {gene}.",
                                event.get("source") or "CNV BED"))
        points = sum(e["points"] for e in evidence)
        scored.append({
            "variant_id": event.get("id") or f"CNV-{region}-{gene}",
            "gene": gene,
            "hgvs": None,
            "protein": None,
            "consequences": [f"copy_number_{kind.lower() or 'variant'}"],
            "zygosity": event.get("zygosity"),
            "segregation": event.get("segregation"),
            "points": points,
            "category": category(points),
            "evidence": evidence,
            "cnv": event,
        })
    return scored


def rank_genes(scored_variants, phenotype=None, panel_genes=None):
    """Group scored variants by gene and rank the genes.

    gene score = best variant's points + two-hit bonus + phenotype points + panel prior
    phenotype: optional {gene: {"points": int, "reason": str, "source": str}}
    panel_genes: optional set/dict of gene symbols on a matched PanelApp panel.
    """
    phenotype = phenotype or {}
    panel_genes = panel_genes or {}
    if isinstance(panel_genes, (set, list, tuple)):
        panel_genes = {g: {"panel": "PanelApp", "url": None} for g in panel_genes}
    by_gene = {}
    for v in scored_variants:
        if v["gene"] and v["points"] is not None:
            by_gene.setdefault(v["gene"], []).append(v)

    ranked = []
    for gene, variants in by_gene.items():
        variants.sort(key=lambda v: -v["points"])
        hits = [v for v in variants if v["points"] >= QUALIFYING_POINTS]
        evidence = []
        confirmed_biallelic = any(v["zygosity"] in ("homozygous", "hemizygous") for v in hits)
        het_hits = [v for v in hits if v.get("zygosity") == "heterozygous"]
        if confirmed_biallelic:
            evidence.append(_ev("two_hits", TWO_HIT_BONUS,
                                f"{len(hits)} qualifying variant(s) with homozygous/hemizygous genotype: "
                                "fits a recessive or X-linked disease model.",
                                "VCF genotype"))
        elif len(het_hits) >= 2:
            evidence.append(_ev("two_hits_unphased", TWO_HIT_BONUS,
                                f"{len(het_hits)} heterozygous qualifying variants in {gene}: "
                                "counts toward a recessive model BUT phase is unknown (cis vs trans). "
                                "Confirm in-trans (parental genotypes or long read) before relying on this.",
                                "VCF genotype"))
        biallelic = confirmed_biallelic or len(het_hits) >= 2
        if gene in phenotype:
            p = phenotype[gene]
            evidence.append(_ev("PP4_heuristic", p["points"], p["reason"], p["source"]))
            mode = (p.get("inheritance") or "").lower()
            carrier_like = hits and not biallelic and (
                mode == "autosomal recessive inheritance"
                or (mode == "x-linked recessive inheritance" and all(v["zygosity"] == "heterozygous" for v in hits)))
            if carrier_like:
                evidence.append(_ev("inheritance_heuristic", INHERITANCE_PENALTY,
                                    f"RareDx inheritance heuristic (not a published ACMG code): "
                                    f"only one heterozygous qualifying variant, but {p['disease']} is "
                                    f"{p['inheritance'].lower()} — consistent with carrier status; "
                                    f"phase of additional hits unknown.", p["source"]))
        if gene in panel_genes:
            info = panel_genes[gene]
            evidence.append(_ev("panel_prior", PANEL_PRIOR_POINTS,
                                f"{gene} is on PanelApp panel '{info.get('panel')}' "
                                f"(confidence {info.get('confidence', 'green/amber')}) matched to the phenotype.",
                                info.get("url") or "Genomics England PanelApp"))
        ranked.append({
            "gene": gene,
            "score": variants[0]["points"] + sum(e["points"] for e in evidence),
            "best_variant": variants[0]["variant_id"],
            "gene_evidence": evidence,
            "variants": variants,
        })
    return sorted(ranked, key=lambda g: -g["score"])


if __name__ == "__main__":
    # python scoring.py tests/data/parser_test.vcf   (runs the tool chain, then scores)
    import sys

    from tools.clinvar import lookup_variants
    from tools.gnomad import get_frequencies
    from tools.vcf import read_variants
    from tools.vep import annotate_variants

    parsed = read_variants(sys.argv[1] if len(sys.argv) > 1 else "tests/data/parser_test.vcf")
    if not parsed["ok"]:
        sys.exit(parsed["error"])
    vep = annotate_variants([v["variant"] for v in parsed["variants"]])
    ok = [a for a in vep if a["ok"]]
    gnomad = dict(zip([a["variant_id"] for a in ok], get_frequencies([a["variant_id"] for a in ok])))
    clinvar = dict(zip([a["variant_id"] for a in ok], lookup_variants(ok)))
    scored = [score_variant(a, gnomad.get(a.get("variant_id")), clinvar.get(a.get("variant_id")), v["zygosity"])
              for a, v in zip(vep, parsed["variants"])]

    for rank, g in enumerate(rank_genes(scored), start=1):
        print(f"#{rank} {g['gene']}  gene score {g['score']}")
        for e in g["gene_evidence"]:
            print(f"   {e['points']:+d} {e['code']}: {e['reason']}")
        for v in g["variants"]:
            print(f"   {v['hgvs']}  {v['protein']}  {v['zygosity']}  ->  {v['points']} points, {v['category']}")
            for e in v["evidence"]:
                print(f"      {e['points']:+d} {e['code']}: {e['reason']}")
