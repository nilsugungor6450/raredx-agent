"""Markdown report for one agent run.

Facts in the tables come straight from tool results (VEP, gnomAD, ClinVar, scoring).
Only the "Agent interpretation" section is written by the LLM, and it is labelled so.
"""
from pathlib import Path

REPORTS_DIR = Path(__file__).resolve().parent / "reports"

DISCLAIMER = (
    "> **Research-support tool, not a diagnosis.** Points are a transparent ACMG-inspired ranking, "
    "not a clinical ACMG/AMP classification. De novo / segregation points apply only when a trio VCF "
    "is provided; functional assays are not assessed. All findings must be reviewed by a qualified "
    "clinical geneticist."
)


def _link(text, url):
    return f"[{text}]({url})" if url and str(url).startswith("http") else text


def _variant_table(genes, raw, limit=5):
    rows = ["| Rank | Gene | Gene score | Variant | Protein | Zygosity | Points | Category | ClinVar |",
            "|---|---|---|---|---|---|---|---|---|"]
    for rank, g in enumerate(genes[:limit], start=1):
        for v in g["variants"][:3]:
            c = raw[v["variant_id"]]["clinvar"]
            clinvar = (_link(f"{c['clinvar_id']} {c['classification']} ({c['stars']}*)", c["url"])
                       if c.get("ok") and c.get("found") else "not in ClinVar")
            rows.append(f"| {rank} | {g['gene']} | {g['score']} | {v['hgvs']} | {v['protein'] or '-'} | "
                        f"{v['zygosity'] or '-'} | {v['points']} | {v['category']} | {clinvar} |")
    return "\n".join(rows)


def _evidence_section(gene):
    lines = [f"### {gene['gene']} (gene score {gene['score']})"]
    for e in gene["gene_evidence"]:
        lines.append(f"- **{e['code']} {e['points']:+d}**: {e['reason']}")
    for v in gene["variants"][:3]:
        lines.append(f"\n**{v['hgvs']}** ({v['protein'] or 'no protein change'}, {v['zygosity'] or 'zygosity unknown'})"
                     f": {v['points']} points, {v['category']}")
        for e in v["evidence"]:
            lines.append(f"- {e['code']} {e['points']:+d}: {e['reason']} *(source: {_link(e['source'], e['source'])})*")
    return "\n".join(lines)


def _paper(p):
    return f"{_link('PMID ' + p['pmid'], p['url'])} ({p['year']}, {p['journal']}): {(p['title'] or '').rstrip('.')}"


def _literature_section(picks, literature):
    if not literature:
        return []
    out = ["", "## Literature (PubMed)"]
    papers = {p["pmid"]: p for r in literature.values()
              for p in r["cited_in_clinvar_for_this_variant"] + r["mention_this_protein_change"]
              + r["gene_disease"]["most_relevant"]}
    if picks:
        out.append("**Key publications chosen by the agent:**")
        out += [f"- {_paper(papers[p['pmid']])}. *{p.get('relevance', '')}*" if p["pmid"] in papers
                else f"- PMID {p['pmid']} (not returned by the tool; ignore)" for p in picks]
    for gene, r in literature.items():
        out += ["", f"**{gene}, papers cited in ClinVar for this variant:**"]
        out += [f"- {_paper(p)}" for p in r["cited_in_clinvar_for_this_variant"]] or ["- none"]
        out += [f"**{gene} + {r['disease'] or 'variants'}: {r['gene_disease']['total_papers']} papers; most relevant:**"]
        out += [f"- {_paper(p)}" for p in r["gene_disease"]["most_relevant"]] or ["- none"]
    return out


def _therapy_section(hypotheses, therapy):
    out = ["", "## Therapy and drug-repurposing hypotheses",
           "> Research hypotheses from Open Targets, PubMed/Europe PMC, and ClinicalTrials.gov — "
           "**not treatment advice**."]
    if hypotheses:
        out += ["", "| Drug | Level | Stage / PMID / NCT | Rationale (agent) | Caution |",
                "|---|---|---|---|---|"]
        for h in hypotheses:
            stage = (h.get("stage")
                     or (f"PMID {h['pmid']}" if h.get("pmid") else None)
                     or (h.get("nct_id") if h.get("nct_id") else "-"))
            out.append(f"| {h.get('drug')} | {h.get('level')} | {stage} | "
                       f"{(h.get('rationale') or '').replace('|', '/')} | {(h.get('caution') or '-').replace('|', '/')} |")
    for gene, result in therapy.items():
        if result.get("disease_mechanism"):
            out += ["", f"**Inferred disease mechanism for {gene}:** {result['disease_mechanism']}"]
        t = result["target"]
        if t["ok"]:
            out += ["", f"**{gene}, drugs acting on the gene** ({_link('Open Targets', t['url'])}: "
                        f"{t['drug_count']} rows; tractability: {', '.join(t['tractable']) or 'none'})"]
            out += [f"- {_link(d['drug'], d['url'])} ({d['stage']}): {d['mechanism']}"
                    + (f". **Caution:** {d['direction_caution']}" if d.get("direction_caution") else "")
                    + (f". Note: {d['direction_note']}" if d.get("direction_note") else "")
                    for d in t["drugs"][:5]] or ["- none"]
            if t["pathways"]:
                out.append("- Pathways (Reactome): " + "; ".join(p["name"] for p in t["pathways"]))
        for dis in result["diseases"]:
            if dis["ok"]:
                out += ["", f"**{dis['name']}, drugs for the disease** ({_link('Open Targets', dis['url'])}: "
                            f"{dis['drug_count']} rows)"]
                out += [f"- {_link(d['drug'], d['url'])} ({d['stage']}): {d['mechanism']}"
                        + (f" (targets {', '.join(d['drug_targets'])})" if d["drug_targets"] else "")
                        for d in dis["drugs"][:6]] or ["- none"]
        neighbors = result.get("pathway_neighbors") or {}
        if neighbors.get("drugs"):
            out += ["", f"**Neighbor-gene drugs** (same disease association):"]
            out += [f"- {_link(d['drug'], d.get('url'))} ({d.get('stage')}): via {d.get('neighbor_gene')} "
                    f"/ {d.get('shared_disease')}" for d in neighbors["drugs"][:6]]
        lit = result.get("literature_repurposing") or {}
        if lit.get("ok"):
            n = lit.get("total_unique_papers") or len(lit.get("papers") or [])
            out += ["", f"**{gene}, literature drug-repurposing scan** ({n} papers):"]
            for p in lit.get("papers") or []:
                buckets = ", ".join(p.get("buckets") or []) or "repurposing"
                out.append(f"- {_paper(p)} [{buckets}]")
                if p.get("abstract"):
                    out.append(f"  - Abstract (excerpt): {p['abstract'][:320].rstrip()}…")
        trials = result.get("clinical_trials") or {}
        if trials.get("ok") and trials.get("studies"):
            out += ["", f"**ClinicalTrials.gov** ({trials.get('total_count') or len(trials['studies'])} hits):"]
            for s in trials["studies"][:6]:
                drugs = ", ".join(i["name"] for i in s.get("interventions") or []) or "no drug listed"
                out.append(f"- {_link(s['nct_id'], s.get('url'))} ({', '.join(s.get('phases') or []) or 'phase?'}): "
                           f"{drugs} — {(s.get('title') or '')[:100]}")
    return out


def build_report(run):
    case, final, triage = run.case, run.final, run.triage
    out = [f"# RareDx report: {case.get('title', case.get('id'))}", "", DISCLAIMER, "",
           "## Case", f"- **Phenotype:** {case['phenotype']}",
           f"- **Variant file:** {Path(case['variants_file']).name}"]
    if run.hpo_terms:
        terms = ", ".join(f"{_link(t['id'], 'https://hpo.jax.org/browse/term/' + t['id'])} {t['name']}"
                          for t in run.hpo_terms)
        out.append(f"- **HPO terms (mapped by the agent, verified via Monarch):** {terms}")
    if triage:
        c = triage["counts"]
        out.append(f"- **Variants:** {c['variants_in_file']} read, {c['annotated']} annotated, "
                   f"{c['candidates']} protein-affecting candidates scored")
        out += [f"- **Warning:** {w}" for w in triage["warnings"]]

    out += ["", "## Agent interpretation (written by Grok, based on the tool results below)"]
    if final:
        out += [final.get("summary", ""), "",
                "| # | Gene | Variants | Phenotype fit | Assessment |", "|---|---|---|---|---|"]
        for i, cand in enumerate(final.get("candidates", []), start=1):
            out.append(f"| {i} | {cand.get('gene')} | {', '.join(cand.get('variant_ids', []))} | "
                       f"{cand.get('phenotype_fit')} | {cand.get('assessment', '').replace('|', '/')} |")
        out += ["", f"**Limitations (agent):** {final.get('limitations', '')}"]
        out += _literature_section(final.get("key_publications") or [], run.literature)
        out += _therapy_section(final.get("therapy_hypotheses") or [], run.therapy)
    else:
        out.append("_The agent did not finish; see warnings._")
    for w in run.warnings:
        out.append(f"\n> Warning: {w}")

    if triage and triage["genes"]:
        out += ["", "## Ranked candidates (deterministic scoring)", _variant_table(triage["genes"], triage["raw"]),
                "", "## Evidence for the top candidates"]
        out += [_evidence_section(g) for g in triage["genes"][:3]]

    out += ["", "## Agent steps", "| Step | Tool | Why | Result |", "|---|---|---|---|"]
    for s in run.steps:
        out.append(f"| {s['step']} | {s['tool']} {s['args'] or ''} | {s['reason']} | {s['summary']} |")

    u = run.usage
    out += ["", "## Sources and run details",
            "Ensembl VEP REST (GRCh38) · gnomAD v4 · ClinVar (NCBI E-utilities) · HPO / Monarch Initiative "
            "(phenotype similarity, inheritance) · Genomics England PanelApp · PubMed + Europe PMC "
            "(gene/disease + drug-repurposing abstracts) · ClinicalTrials.gov · Open Targets Platform "
            "(drugs, neighbor targets, tractability, Reactome) · scoring: Tavtigian 2020 "
            "(PMID 32720330), Pejaver 2022 (PMID 36413997), Richards 2015 (PMID 25741868); "
            "phenotype/inheritance/panel/CNV/trio points are research heuristics.",
            f"Model {u.get('model')} · {u['llm_calls']} LLM calls ({u['cached_calls']} from cache) · "
            f"{u['input_tokens']} input / {u['output_tokens']} output tokens · estimated cost ${u['cost_usd']:.4f}"]
    return "\n".join(out) + "\n"


def write_report(run):
    REPORTS_DIR.mkdir(exist_ok=True)
    path = REPORTS_DIR / f"{run.case.get('id', 'case')}.md"
    path.write_text(build_report(run))
    return path
