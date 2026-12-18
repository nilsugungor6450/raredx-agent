"""RareDx Agent: a shared Streamlit workspace.

Pages: Analyze (run the agent live), Case library (shared analyses), Benchmark, Method.
Run locally:  streamlit run app.py
On Streamlit Community Cloud the keys come from the app's Secrets (same names as in .env).
Look and feel (styles, graphics, charts) live in ui.py.
"""
import json
import os
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import streamlit as st

import ui

ROOT = Path(__file__).resolve().parent
LIBRARY = ROOT / "library"   # curated runs, committed to git: everyone with the link sees them
RUNS = ROOT / "runs"         # runs made on this server (lost when a cloud app restarts)
UPLOADS = RUNS / "uploads"   # uploaded files, deleted right after the analysis
PRIVATE = RUNS / "private"   # uploaded cases' results, one folder per browser session, never listed
DEMO_CASES = sorted(ROOT.glob("demo_case/*/case.json"))
MAX_RUNS_PER_SESSION = 3     # protects the API budget of a public deployment
MODELS = {"grok-4.7 (most capable)": "grok-4.7",
          "grok-4.20 non-reasoning (cheaper)": "grok-4.20-0309-non-reasoning"}
SOURCES = [("Ensembl VEP", "annotation"), ("gnomAD v4", "frequency"), ("ClinVar", "significance"),
           ("HPO / Monarch", "phenotype"), ("PanelApp", "chip"), ("PubMed / Europe PMC", "literature"),
           ("ClinicalTrials.gov", "pill"), ("Open Targets", "therapy"),
           ("Grok (xAI)", "reasoning")]

st.set_page_config(page_title="RareDx Agent", page_icon=":material/genetics:", layout="wide")
ui.apply_theme()

# Streamlit Cloud: copy Secrets into environment variables, which llm.py reads.
try:
    for key in ("XAI_API_KEY", "XAI_BASE_URL", "XAI_MODEL"):
        if key in st.secrets:
            os.environ.setdefault(key, str(st.secrets[key]))
except Exception:  # no secrets.toml locally: .env is used instead
    pass

import report  # noqa: E402  (imported after the secrets are in place)
from agent import generic_file_name, load_case, run_agent, save_run  # noqa: E402
from scoring import rank_genes  # noqa: E402


def session_id():
    """Random ID for this browser session (keeps uploaded cases private to it)."""
    return st.session_state.setdefault("session_id", uuid.uuid4().hex[:12])


# --- loading saved runs ---------------------------------------------------------------
def as_run(data):
    """A saved run (JSON) in the shape report.py expects."""
    defaults = {"triage": None, "extra": {}, "hpo_terms": [], "therapy": {}, "literature": {},
                "steps": [], "final": None, "warnings": [], "usage": {}}
    return SimpleNamespace(**{**defaults, **data})


def top_gene(data):
    return ((data.get("final") or {}).get("candidates") or [{}])[0].get("gene")


def saved_runs():
    """Every saved run (shared library first, then this server), newest first."""
    items = []
    for folder, shared in ((LIBRARY, True), (RUNS, False)):
        for path in folder.glob("*.json"):
            try:
                data = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            items.append({"path": path, "shared": shared, "data": data, "created": data.get("created", ""),
                          "title": data["case"].get("title", path.stem), "top": top_gene(data) or "unfinished",
                          "model": (data.get("usage") or {}).get("model", "?")})
    return sorted(items, key=lambda i: i["created"], reverse=True)


# --- rendering a run --------------------------------------------------------------------
def show_event(event, box):
    """One live step of the agent, appended to the status box."""
    with box:
        if event["type"] == "tool":
            ui.step(event)
        elif event["type"] == "message":
            with st.expander(f"Step {event['step']}: note from the agent"):
                st.markdown(event["text"])
        else:
            st.error(event["text"])


def candidates_table(triage):
    rows = []
    for rank, g in enumerate(triage["genes"][:10], start=1):
        v = g["variants"][0]
        c = triage["raw"][v["variant_id"]]["clinvar"]
        rows.append({
            "Rank": rank, "Gene": g["gene"], "Gene score": g["score"],
            "Best variant": v["hgvs"], "Protein": v["protein"] or "-", "Zygosity": v["zygosity"] or "-",
            "Variant points": v["points"], "Category": v["category"],
            "ClinVar": f"{c['classification']} ({c['stars']} star)" if c.get("ok") and c.get("found")
            else "not in ClinVar",
            "Gene-level evidence": ", ".join(f"{e['code']} {e['points']:+d}" for e in g["gene_evidence"]) or "-",
        })
    scores = [r["Gene score"] for r in rows] or [0]
    st.dataframe(rows, hide_index=True, width="stretch", column_config={
        "Gene score": st.column_config.ProgressColumn(
            "Gene score", format="%d", min_value=min(0, min(scores)), max_value=max(1, max(scores)))})


def evidence_tab(triage, key):
    genes = triage["genes"][:3]
    if not genes:
        st.caption("No candidate genes.")
        return
    index = st.radio("Candidate", range(len(genes)), horizontal=True, key=key,
                     format_func=lambda i: f"{genes[i]['gene']} (score {genes[i]['score']})")
    gene = genes[index]
    if gene["gene_evidence"]:
        ui.label("Gene-level evidence", "target")
        for e in gene["gene_evidence"]:
            st.markdown(f"- **{e['code']} {e['points']:+d}**: {e['reason']}")
    for v in gene["variants"][:3]:
        with st.container(border=True):
            st.markdown(f"**{v['hgvs']}** &nbsp; {v['protein'] or 'no protein change'}, "
                        f"{v['zygosity'] or 'zygosity unknown'}")
            ui.category_scale(v["points"])
            ui.evidence_bars(v)
            with st.expander("Why each point was given"):
                for e in v["evidence"]:
                    src = f"[source]({e['source']})" if str(e["source"]).startswith("http") else e["source"]
                    st.markdown(f"- `{e['code']} {e['points']:+d}` {e['reason']} *({src})*")


def verdict(final, triage, usage):
    top = final["candidates"][0]
    genes = (triage or {}).get("genes", [])
    names = [g["gene"] for g in genes]
    side = []
    if top["gene"] in names:
        i = names.index(top["gene"])
        side.append(f"Gene score {genes[i]['score']}, #{i + 1} in the deterministic ranking")
        others = [g for g in genes if g["gene"] != top["gene"]]
        if others:
            side.append(f"Next candidate: {others[0]['gene']} ({others[0]['score']})")
    side.append(f"Model {usage.get('model', 'n/a')}")
    ui.verdict(top["gene"], top.get("phenotype_fit"), top.get("variant_ids", []), side)


def show_run(data):
    run = as_run(data)
    case, final, triage, usage = run.case, run.final, run.triage, run.usage
    key = f"{case.get('id')}-{data.get('created')}"
    st.markdown(f"### {case.get('title', case.get('id'))}")
    ui.card("Patient phenotype", case["phenotype"], "user")
    if run.hpo_terms:
        ui.label("Phenotype terms, each verified against the HPO", "check")
        st.markdown(" &middot; ".join(f"[{t['id']}](https://hpo.jax.org/browse/term/{t['id']}) {t['name']}"
                                      for t in run.hpo_terms))
    for w in run.warnings:
        st.warning(w, icon=":material/warning:")

    if final and final.get("candidates"):
        verdict(final, triage, usage)
        with st.container(border=True):
            ui.label("Agent interpretation", "chip")
            st.markdown(final.get("summary", ""))
    else:
        ui.verdict_failed("The agent did not finish this case. The warnings above say why.")

    counts = (triage or {}).get("counts", {})
    ui.stats([("file", counts.get("variants_in_file", "-"), "Variants in the file"),
              ("filter", counts.get("candidates", "-"), "Protein-affecting candidates"),
              ("route", len(run.steps), "Agent steps"),
              ("coin", f"${usage.get('cost_usd', 0):.3f}", "Estimated model cost")])

    tabs = st.tabs(["Ranking", "Evidence", "Literature", "Therapy", "Agent steps", "Report"])
    with tabs[0]:
        if triage:
            left, right = st.columns([1, 1.25], gap="large")
            with left:
                ui.label("From file to candidate", "filter")
                ui.funnel([("Variants in the file", counts["variants_in_file"]),
                           ("Annotated by VEP", counts["annotated"]),
                           ("Protein-affecting candidates", counts["candidates"]),
                           ("Genes ranked", len(triage["genes"])),
                           ("Genes matched to phenotype", len(triage.get("phenotype_matches") or {}))])
            with right:
                ui.label("What each gene score is made of", "layers")
                ui.score_composition(triage["genes"])
            candidates_table(triage)
            st.caption("Deterministic scoring, rules on the Method page. The agent's interpretation is above.")
        else:
            st.caption("The agent did not reach the triage step.")
    with tabs[1]:
        if triage:
            evidence_tab(triage, key=f"evidence-{key}")
    with tabs[2]:
        st.markdown("\n".join(report._literature_section((final or {}).get("key_publications") or [],
                                                         run.literature)) or "_No literature step in this run._")
    with tabs[3]:
        chosen = {(h.get("drug") or "").upper() for h in (final or {}).get("therapy_hypotheses") or []}
        if run.therapy:
            ui.label("Open Targets drugs by clinical stage (faded: not named by the agent)", "pill")
            if not ui.drug_stages(run.therapy, chosen):
                st.caption("Open Targets lists no drug for these genes or their diseases.")
            lit_papers = [p for r in run.therapy.values()
                          for p in ((r.get("literature_repurposing") or {}).get("papers") or [])]
            if lit_papers:
                ui.label(f"Literature repurposing scan ({len(lit_papers)} papers)", "book")
                for p in lit_papers[:8]:
                    buckets = ", ".join(p.get("buckets") or [])
                    st.markdown(f"- [PMID {p['pmid']}]({p.get('url')}) ({p.get('year')}, {buckets}): "
                                f"{(p.get('title') or '').rstrip('.')}")
            trials = [s for r in run.therapy.values()
                      for s in ((r.get("clinical_trials") or {}).get("studies") or [])]
            if trials:
                ui.label(f"ClinicalTrials.gov ({len(trials)} studies)", "pill")
                for s in trials[:6]:
                    drugs = ", ".join(i["name"] for i in s.get("interventions") or [])
                    st.markdown(f"- [{s['nct_id']}]({s.get('url')}) ({', '.join(s.get('phases') or [])}): "
                                f"{drugs or '—'} — {(s.get('title') or '')[:100]}")
        st.markdown("\n".join(report._therapy_section((final or {}).get("therapy_hypotheses") or [],
                                                      run.therapy)))
    with tabs[4]:
        tool_steps = [s for s in run.steps if s.get("type", "tool") == "tool"]
        for i, s in enumerate(tool_steps):
            ui.step(s, last=i == len(tool_steps) - 1)
        if not tool_steps:
            st.caption("No tool calls recorded.")
    with tabs[5]:
        markdown = report.build_report(run)
        c1, c2 = st.columns(2)
        c1.download_button("Download report (.md)", markdown, file_name=f"{case.get('id', 'case')}_report.md",
                           icon=":material/description:", width="stretch")
        c2.download_button("Download full run (.json)", json.dumps(data, default=str),
                           file_name=f"{case.get('id', 'case')}_run.json", icon=":material/download:",
                           width="stretch", help="Share this file: anyone can open it in the Case library.")
        st.markdown(markdown)


# --- pages ------------------------------------------------------------------------------
def page_analyze():
    ui.hero("Rare-disease variant interpretation", "RareDx Agent",
            "From a patient's variants and phenotype to ranked candidate genes, the evidence behind each one, "
            "and therapy hypotheses. Every claim traces back to a public database.",
            [("layers", "10+ public data sources"), ("check", "Every claim traced to its source"),
             ("alert", "Research support, not a diagnosis")])

    left, right = st.columns([1.7, 1], gap="large")
    upload = None
    cnv_upload = None
    with left, st.container(border=True):
        ui.label("Patient case", "user")
        source = st.radio("Input", ["Demo case", "Upload your own"], horizontal=True,
                          label_visibility="collapsed")
        if source == "Demo case":
            cases = {load_case(p)["title"]: p for p in DEMO_CASES}
            case = load_case(cases[st.selectbox("Case", list(cases))])
            case.pop("hpo_terms", None)  # the agent maps the phenotype itself
            ui.card(None, case["phenotype"])
            st.caption("Synthetic case: a real pathogenic ClinVar variant hidden among real benign and carrier "
                       "variants. Not a real patient.")
        else:
            st.warning("Do not upload identifiable patient data: variants go to public APIs (Ensembl, gnomAD, "
                       "NCBI, Monarch, Open Targets) and the phenotype text to the LLM provider (xAI). The "
                       "analysis stays private to this browser session; download the run file to keep it.",
                       icon=":material/shield:")
            upload = st.file_uploader("Variant file (VCF on GRCh38, or one HGVS / chrom-pos-ref-alt per line)",
                                      type=["vcf", "gz", "txt"], key="variant_upload")
            pheno_upload = st.file_uploader(
                "Phenotype file (plain text, English — e.g. sex, age, clinical features)",
                type=["txt", "md"], key="pheno_upload")
            cnv_upload = st.file_uploader("Optional CNV BED/TSV (chrom start end type)",
                                          type=["bed", "tsv", "txt"], key="cnv_upload")
            with st.expander("Optional trio sample names (multi-sample VCF)"):
                trio_proband = st.text_input("Proband sample", placeholder="defaults to first sample")
                trio_mother = st.text_input("Mother sample")
                trio_father = st.text_input("Father sample")
            phenotype = ""
            if pheno_upload:
                try:
                    phenotype = pheno_upload.getvalue().decode("utf-8").strip()
                except UnicodeDecodeError:
                    phenotype = pheno_upload.getvalue().decode("latin-1").strip()
                if phenotype:
                    with st.expander("Phenotype preview", expanded=False):
                        st.text(phenotype[:2000] + ("…" if len(phenotype) > 2000 else ""))
            case = ({"title": "Uploaded case", "private": True, "phenotype": phenotype}
                    if upload and phenotype else None)
            if case and (trio_proband or trio_mother or trio_father):
                case["trio"] = {k: v for k, v in {
                    "proband": trio_proband.strip() or None,
                    "mother": trio_mother.strip() or None,
                    "father": trio_father.strip() or None,
                }.items() if v}

    used = st.session_state.get("runs_used", 0)
    with right, st.container(border=True):
        ui.label("Run the agent", "chip")
        model = MODELS[st.selectbox("Model", list(MODELS))]
        start = st.button("Run the agent", type="primary", width="stretch", icon=":material/play_arrow:",
                          disabled=case is None or used >= MAX_RUNS_PER_SESSION)
        if used >= MAX_RUNS_PER_SESSION:
            st.caption("Run limit for this session reached. Browse the Case library instead.")
        else:
            st.caption(f"{MAX_RUNS_PER_SESSION - used} of {MAX_RUNS_PER_SESSION} runs left in this session. "
                       "A run takes one to three minutes; repeated runs come from the cache.")
        st.markdown("1. Map the phenotype to HPO terms\n2. Triage every variant\n"
                    "3. Investigate the strongest candidates\n4. Find papers and drugs\n5. Write a checked report")

    if start:
        st.session_state["runs_used"] = used + 1
        folder = None
        if case.get("private"):
            # the file is written only now, and its folder is removed right after the run
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            folder = UPLOADS / f"{session_id()}-{stamp}"
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / generic_file_name(upload.name)  # the original file name is never stored
            path.write_bytes(upload.getvalue())
            case = {**case, "id": f"upload-{stamp}", "title": f"Uploaded case ({stamp})",
                    "variants_file": str(path)}
            if cnv_upload:
                cnv_path = folder / "cnvs.bed"
                cnv_path.write_bytes(cnv_upload.getvalue())
                case["cnv_file"] = str(cnv_path)
        with st.status("The agent is working: it decides which tool to call next", expanded=True) as status:
            box = st.container()
            try:
                run = run_agent(case, on_event=lambda e: show_event(e, box), model=model)
            finally:
                if folder:
                    shutil.rmtree(folder, ignore_errors=True)
            # uploaded cases go to a per-session folder that the Case library never lists
            saved = save_run(run, PRIVATE / session_id() if case.get("private") else RUNS)
            status.update(label=f"Finished: {run.usage['llm_calls']} model calls "
                                f"({run.usage['cached_calls']} from cache), about ${run.usage['cost_usd']:.3f}",
                          state="complete" if run.final else "error", expanded=False)
        st.session_state["current_run"] = str(saved)

    if st.session_state.get("current_run"):
        st.divider()
        show_run(json.loads(Path(st.session_state["current_run"]).read_text()))


def page_library():
    ui.page_header("Shared analyses", "Case library",
                   "Curated runs live in the repository's library folder, so everyone with the link opens the "
                   "same cases. Runs made on this server are listed too; uploaded cases never are.")
    shared_file = st.file_uploader("Open a run file someone shared with you (.json)", type=["json"])
    if shared_file:
        show_run(json.loads(shared_file.getvalue()))
        return
    items = saved_runs()
    if not items:
        st.info("No saved runs yet. Run a case on the Analyze page.")
        return
    index = st.selectbox("Saved analyses", range(len(items)), format_func=lambda i: (
        f"{'Shared' if items[i]['shared'] else 'This server'}  |  {items[i]['title']}  |  "
        f"top gene {items[i]['top']}  |  {items[i]['model']}  |  {items[i]['created']}"))
    choice = items[index]
    if not choice["shared"] and st.button("Add this run to the shared library", icon=":material/push_pin:"):
        LIBRARY.mkdir(exist_ok=True)
        target = LIBRARY / choice["path"].name
        target.write_text(choice["path"].read_text())
        st.success(f"Copied to {target.relative_to(ROOT)}. Commit and push it to share it with your team.")
    st.divider()
    show_run(choice["data"])


def benchmark_rows():
    """One row per demo case with a run in the shared library (newest run per case)."""
    runs = {}
    for item in saved_runs():
        if item["shared"]:
            runs.setdefault(item["data"]["case"]["id"], item["data"])
    rows = []
    for path in DEMO_CASES:
        case = json.loads(path.read_text())
        run = runs.get(case["id"])
        if not run or not run.get("triage"):
            continue
        expected = case["expected_gene"]
        with_pheno = [g["gene"] for g in run["triage"]["genes"]]
        without = [g["gene"] for g in rank_genes(list(run["triage"]["scored"].values()))]
        rows.append({"case": case["title"], "expected": expected, "top": top_gene(run),
                     "with": with_pheno.index(expected) + 1 if expected in with_pheno else None,
                     "without": without.index(expected) + 1 if expected in without else None,
                     "steps": len(run.get("steps", [])), "model": run["usage"].get("model"),
                     "cost": run["usage"].get("cost_usd", 0)})
    return rows


def page_benchmark():
    ui.page_header("Evaluation", "Benchmark",
                   "Each demo case hides one real pathogenic ClinVar variant among real benign variants and three "
                   "real carrier variants in recessive genes. The carriers score as high as the true cause, so "
                   "variant scoring alone cannot separate them: only phenotype and inheritance can.")
    rows = benchmark_rows()
    if not rows:
        st.info("No library runs found. Run `python evaluate.py --agent` and add the runs to `library/`.")
        return
    correct = sum(r["top"] == r["expected"] for r in rows)
    ui.stats([("target", f"{correct}/{len(rows)}", "True gene ranked first by the agent"),
              ("route", f"{sum(r['steps'] for r in rows) / len(rows):.1f}", "Agent steps per case"),
              ("coin", f"${sum(r['cost'] for r in rows) / len(rows):.3f}", "Model cost per case")])
    shift = [{"case": r["expected"], "without": r["without"], "with": r["with"]}
             for r in rows if r["with"] and r["without"]]
    if shift:
        with st.container(border=True):
            ui.label("Where the true gene ranks: variant scoring alone, then with phenotype and inheritance",
                     "layers")
            ui.rank_shift(shift)
    st.dataframe([{"Case": r["case"], "True gene": r["expected"], "Agent's first choice": r["top"],
                   "Correct": "yes" if r["top"] == r["expected"] else "no",
                   "Rank, variants only": r["without"], "Rank, with phenotype": r["with"],
                   "Model": r["model"], "Cost": f"${r['cost']:.3f}"} for r in rows],
                 hide_index=True, width="stretch")
    st.caption("Both ranks are recomputed from the saved runs. Reproduce everything with "
               "`python evaluate.py --agent`.")


def page_method():
    ui.page_header("How it works", "Method", "What runs, in what order, and where every number comes from.")
    ui.pipeline()
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        st.markdown("""
**Phenotype.** The clinical text becomes HPO terms, each verified against the Monarch API. An ID the
agent invents is rejected and reported.

**Triage** (deterministic, no language model). Ensembl VEP annotates every variant. Protein-affecting
candidates get their gnomAD frequency and ClinVar significance. Each candidate gene's diseases are
compared with the patient's phenotype, and their inheritance is checked against the zygosity.

**Investigate.** The agent decides which candidates deserve a closer look and which tools to call,
and records why for every call.

**Evidence.** PubMed supplies the papers ClinVar submitters cited and the gene-disease literature.
For therapy: Open Targets (gene, disease, neighbor-gene drugs; LoF/GoF direction), PubMed + Europe
PMC repurposing abstracts, and ClinicalTrials.gov interventional studies. Literature- and
trial-suggested drugs are accepted only when grounded in returned abstracts or NCT interventions.
Trio segregation, CNV BED overlap, and PanelApp priors feed the ranking when provided.

**Report.** Tables come straight from the tools. Only the interpretation is written by the model, and
it is checked: variant IDs, HPO IDs, PMIDs and drug names that no tool returned are flagged.
""")
    with right, st.container(border=True):
        ui.label("Point scale and categories", "layers")
        ui.category_scale()
        st.caption("Variant points add up to a category (Tavtigian 2020, PMID 32720330). The gene score adds "
                   "two-hit, phenotype and inheritance points to the best variant.")
        st.markdown("""
| Evidence | Points | Source |
|---|---|---|
| Predicted loss of function (PVS1, at Strong) | +4 | Ensembl VEP |
| Absent or rare in gnomAD (PM2) | +1 | gnomAD v4 |
| REVEL missense score (PP3 / BP4) | +4 to -4 | Pejaver 2022 |
| Other pathogenic missense, same residue (PM5) | +2 | ClinVar |
| ClinVar assertion, by review stars | ±1 / ±2 / ±4 | ClinVar |
| Too common (BS1 / BA1) | -4 / -8 | gnomAD v4 |
| Healthy homozygotes (BS2) | -2 | gnomAD v4 |
| Two qualifying hits in one gene | +2 | VCF genotype |
| Best phenotype match among candidates | +4 / +2 | Monarch, HPO |
| One heterozygous hit, recessive disease | -3 | Monarch |
""")
        st.caption("Phenotype and inheritance points are our own heuristic, not a published standard.")
    st.info("Research-support tool: it ranks hypotheses for a specialist to examine. It does not make a "
            "diagnosis and does not give treatment advice.", icon=":material/info:")


PAGES = {"Analyze": page_analyze, "Case library": page_library, "Benchmark": page_benchmark,
         "Method": page_method}
with st.sidebar:
    ui.sidebar_brand()
    page = st.radio("Page", list(PAGES), label_visibility="collapsed")
    st.divider()
    ui.sidebar_sources(SOURCES)
    st.caption("Research support only. Not for clinical decisions.")
PAGES[page]()
