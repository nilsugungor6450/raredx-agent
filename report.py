"""Markdown report for one agent run.

Facts in the tables come straight from tool results (VEP, gnomAD, ClinVar, scoring).
Only the "Agent interpretation" section is written by the LLM, and it is labelled so.
"""
from pathlib import Path

REPORTS_DIR = Path(__file__).resolve().parent / "reports"

DISCLAIMER = (
    "> **Research-support tool, not a diagnosis.** Points are a transparent ACMG-inspired ranking, "
    "not a clinical ACMG/AMP classification: segregation, de novo status and functional data were not "
    "assessed. All findings must be reviewed by a qualified clinical geneticist."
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
            "(phenotype similarity, inheritance) · scoring: Tavtigian 2020 (PMID 32720330), Pejaver 2022 "
            "(PMID 36413997), Richards 2015 (PMID 25741868); phenotype/inheritance points are our own heuristic.",
            f"Model {u.get('model')} · {u['llm_calls']} LLM calls ({u['cached_calls']} from cache) · "
            f"{u['input_tokens']} input / {u['output_tokens']} output tokens · estimated cost ${u['cost_usd']:.4f}"]
    return "\n".join(out) + "\n"


def write_report(run):
    REPORTS_DIR.mkdir(exist_ok=True)
    path = REPORTS_DIR / f"{run.case.get('id', 'case')}.md"
    path.write_text(build_report(run))
    return path
