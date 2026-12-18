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
MAX_RUNS_PER_SESSION = 5     # protects the API budget of a public deployment
MODELS = {"grok-4.7 (most capable)": "grok-4.7",
          "grok-4.20 non-reasoning (cheaper)": "grok-4.20-0309-non-reasoning"}
SOURCES = [("Ensembl VEP", "annotation"), ("gnomAD v4", "frequency"), ("ClinVar", "significance"),
           ("HPO / Monarch", "phenotype"), ("PanelApp", "panels"), ("PubMed / Europe PMC", "literature"),
           ("ClinicalTrials.gov", "trials"), ("Open Targets", "therapy"),
           ("BAM/CRAM", "alignment"), ("Grok (xAI)", "reasoning")]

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


def at_a_glance(final, triage):
    """Top evidence a researcher needs before opening the tabs."""
    top = final["candidates"][0]
    gene = top["gene"]
    lines = []
    g = next((x for x in (triage or {}).get("genes", []) if x["gene"] == gene), None)
    if g:
        for e in (g.get("gene_evidence") or [])[:3]:
            prefix = "⚠ " if e.get("code") == "two_hits_unphased" else ""
            lines.append(f"{prefix}**{e['code']}** ({e['points']:+d}): {e['reason']}")
        for v in g.get("variants") or []:
            scored = sorted((e for e in v.get("evidence") or [] if e.get("points")),
                            key=lambda e: -abs(e["points"]))
            for e in scored[:3]:
                lines.append(f"**{e['code']}** ({e['points']:+d}): {e['reason']}")
            break
    for p in (final.get("key_publications") or [])[:1]:
        pmid = p.get("pmid")
        if pmid:
            lines.append(f"**PMID [{pmid}](https://pubmed.ncbi.nlm.nih.gov/{pmid}/)**: "
                         f"{p.get('relevance') or 'cited by the agent'}")
    for h in (final.get("therapy_hypotheses") or [])[:1]:
        drug = h.get("drug")
        if drug:
            lines.append(f"**Therapy hypothesis:** {drug} ({h.get('level') or 'see Therapy tab'})")
    if not lines:
        return
    with st.container(border=True):
        ui.label("At a glance — why this gene", "target")
        for line in lines[:6]:
            st.markdown(f"- {line}")
        st.caption("Full scoring, papers and trials are in the tabs below. Download the markdown report to keep.")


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
        at_a_glance(final, triage)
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


def _decode_text(uploaded):
    raw = uploaded.getvalue()
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1", errors="replace")


def _classify_uploads(files):
    """Split mixed uploads into phenotype / variants / cnv / alignment."""
    out = {"phenotype": None, "variants": None, "cnv": None, "alignment": None, "index": None, "notes": []}
    for f in files or []:
        name = (f.name or "").lower()
        if name.endswith((".bam", ".cram")):
            out["alignment"] = f
        elif name.endswith((".bai", ".crai", ".csi")):
            out["index"] = f
        elif name.endswith((".bed",)) or (name.endswith(".tsv") and "cnv" in name):
            out["cnv"] = f
        elif name.endswith((".vcf", ".vcf.gz")) or name.endswith(".gz") and "vcf" in name:
            out["variants"] = f
        elif name.endswith((".md",)) or name.endswith("phenotype.txt") or "pheno" in name:
            out["phenotype"] = f
        elif name.endswith(".txt"):
            text = _decode_text(f)
            if text.lstrip().startswith("##fileformat=VCF") or text.lstrip().startswith("#CHROM"):
                out["variants"] = f
            elif out["phenotype"] is None:
                out["phenotype"] = f
            else:
                out["variants"] = out["variants"] or f
        else:
            out["notes"].append(f"Ignored unsupported file: {f.name}")
    return out


# --- pages ------------------------------------------------------------------------------
def page_analyze():
    ui.hero(
        "Rare-disease genetics",
        "RareDx",
        "Built for bioinformatics and clinical-genetics workflows: upload a case or start from a demo, "
        "get a ranked shortlist with sources you can open, then download the report.",
    )

    mode = st.radio("Case source", ["Demo library", "Compose a case"], horizontal=True,
                    label_visibility="collapsed", key="case_source")
    used = st.session_state.get("runs_used", 0)
    case = None
    classified = None
    prompt = ""

    if mode == "Demo library":
        st.caption("Ready-made cases with phenotype notes + a GRCh38 VCF already attached. "
                   "Your own files go under Compose a case.")
        cases = {load_case(p)["title"]: p for p in DEMO_CASES}
        case = load_case(cases[st.selectbox("Demo case", list(cases))])
        case.pop("hpo_terms", None)
        from tools.vcf import read_variants
        parsed = read_variants(case["variants_file"], trio=case.get("trio"))
        n_var = len(parsed.get("variants") or [])
        vcf_name = Path(case["variants_file"]).name
        ui.pills([("Phenotype notes", "teal"), (f"VCF · {n_var} variants", "violet"),
                  ("GRCh38", "slate")])
        left, right = st.columns([1.35, 1], gap="medium")
        with left:
            ui.card("Phenotype", case["phenotype"], "user")
        with right:
            ui.label("Genetic input", "dna")
            st.markdown(f"**`{vcf_name}`** — GRCh38 called variants (VCF)")
            skipped = {k: v for k, v in (parsed.get("skipped") or {}).items() if v}
            skip_note = (" · skipped " + ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in skipped.items())
                         if skipped else "")
            st.caption(f"{n_var} variants carried in the VCF{skip_note}")
            preview = parsed.get("variants") or []
            if preview:
                st.dataframe(
                    [{"Variant": v.get("variant"), "Zygosity": v.get("zygosity") or "—"}
                     for v in preview[:6]],
                    hide_index=True, width="stretch")
                if n_var > 6:
                    st.caption(f"Showing 6 of {n_var}. Full file is used when you Run RareDx.")
            st.caption("Synthetic demo: one real ClinVar pathogenic variant among benign + carrier decoys. "
                       "Expected gene is held out from the agent.")
    else:
        ui.composer_banner(
            "Paste clinical notes below, or attach phenotype + variant files. "
            "Do not upload identifiable patient data — variants hit public APIs; phenotype text goes to the model.",
            "Accepted: VCF / VCF.gz · HGVS list · phenotype .txt/.md · CNV BED · BAM / CRAM (+ .bai/.crai)",
        )
        files = st.file_uploader(
            "Attach phenotype, VCF/HGVS, optional BAM/CRAM or CNV",
            type=["vcf", "gz", "txt", "md", "bed", "tsv", "bam", "cram", "bai", "crai", "csi"],
            accept_multiple_files=True,
            key="chat_attachments",
        )
        prompt = st.text_area(
            "Message",
            height=110,
            placeholder="Sex: female. Age 4 years. Clinical features: febrile seizures, ataxia… "
                        "(or attach a phenotype .txt and leave a short note here)",
            label_visibility="collapsed",
            key="composer_message",
        )
        classified = _classify_uploads(files)
        phenotype = (prompt or "").strip()
        if classified.get("phenotype"):
            file_pheno = _decode_text(classified["phenotype"]).strip()
            phenotype = f"{file_pheno}\n{phenotype}".strip() if phenotype else file_pheno
        if classified.get("notes"):
            for n in classified["notes"]:
                st.caption(n)
        if classified.get("alignment") and not classified.get("variants"):
            st.info("BAM/CRAM attached. RareDx reads alignment headers for context but still needs "
                    "called variants (VCF or HGVS list) to triage.", icon=":material/info:")
        ready = bool(phenotype and classified.get("variants"))
        case = ({"title": "Uploaded case", "private": True, "phenotype": phenotype}
                if ready else None)
        with st.expander("Optional trio sample names", expanded=False):
            trio_proband = st.text_input("Proband", placeholder="first VCF sample by default")
            trio_mother = st.text_input("Mother")
            trio_father = st.text_input("Father")
        if case and (trio_proband or trio_mother or trio_father):
            case["trio"] = {k: v for k, v in {
                "proband": trio_proband.strip() or None,
                "mother": trio_mother.strip() or None,
                "father": trio_father.strip() or None,
            }.items() if v}

    c1, c2 = st.columns([2, 1])
    with c1:
        model = MODELS[st.selectbox("Model", list(MODELS), label_visibility="collapsed")]
    with c2:
        start = st.button("Run RareDx", type="primary", width="stretch",
                          disabled=case is None or used >= MAX_RUNS_PER_SESSION)
    if used >= MAX_RUNS_PER_SESSION:
        st.caption("Session run limit reached.")
    else:
        st.caption(f"{MAX_RUNS_PER_SESSION - used} runs left this session · research support, not a diagnosis")

    if start:
        st.session_state["runs_used"] = used + 1
        folder = None
        if case.get("private"):
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            folder = UPLOADS / f"{session_id()}-{stamp}"
            folder.mkdir(parents=True, exist_ok=True)
            vfile = classified["variants"]
            path = folder / generic_file_name(vfile.name)
            path.write_bytes(vfile.getvalue())
            case = {**case, "id": f"upload-{stamp}", "title": f"Uploaded case ({stamp})",
                    "variants_file": str(path)}
            if classified.get("cnv"):
                cnv_path = folder / "cnvs.bed"
                cnv_path.write_bytes(classified["cnv"].getvalue())
                case["cnv_file"] = str(cnv_path)
            if classified.get("alignment"):
                from tools.bam import inspect_alignment
                aln_name = "alignment.cram" if classified["alignment"].name.lower().endswith(".cram") \
                    else "alignment.bam"
                aln_path = folder / aln_name
                aln_path.write_bytes(classified["alignment"].getvalue())
                if classified.get("index"):
                    idx = classified["index"]
                    (folder / idx.name.replace(" ", "_")).write_bytes(idx.getvalue())
                case["alignment_file"] = str(aln_path)
                case["alignment_meta"] = inspect_alignment(aln_path)
        with st.status("RareDx is working", expanded=True) as status:
            box = st.container()
            try:
                run = run_agent(case, on_event=lambda e: show_event(e, box), model=model)
            finally:
                if folder:
                    shutil.rmtree(folder, ignore_errors=True)
            saved = save_run(run, PRIVATE / session_id() if case.get("private") else RUNS)
            status.update(label=f"Finished · {run.usage['llm_calls']} model calls · "
                                f"~${run.usage['cost_usd']:.3f}",
                          state="complete" if run.final else "error", expanded=False)
        st.session_state["current_run"] = str(saved)

    if st.session_state.get("current_run"):
        st.divider()
        show_run(json.loads(Path(st.session_state["current_run"]).read_text()))


def page_library():
    ui.page_header("Shared analyses", "Case library",
                   "Reopen finished agent runs without waiting for the model again. Shared JSON lives in "
                   "library/; server runs appear here too. Uploaded private cases are never listed.")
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
        rows.append({
            "id": case["id"], "case": case["title"], "expected": expected, "top": top_gene(run),
            "with": with_pheno.index(expected) + 1 if expected in with_pheno else None,
            "without": without.index(expected) + 1 if expected in without else None,
            "steps": len(run.get("steps", [])), "model": run["usage"].get("model"),
            "cost": run["usage"].get("cost_usd", 0), "run": run,
            "phenotype": case.get("phenotype", ""),
        })
    return rows


def page_benchmark():
    ui.page_header(
        "Demo scorecard",
        "Benchmark",
        "Did phenotype + the agent find the planted disease gene in each Demo library case?",
    )
    st.markdown("""
**What this page is:** a readout of **already finished** runs of the three Demo library cases
(saved under `library/`). You do not start a new analysis here — use **Analyze → Demo library** for that.

**What the test is:** each demo VCF mixes one real pathogenic variant with benign noise **and**
three hard **carrier** decoys (pathogenic variants in PAH, CFTR, GJB2). Those carriers often score
as high as the true gene on variant evidence alone. Only **phenotype + inheritance** should pull
the right gene to the top — that is what the grey→teal chart shows.
""")

    rows = benchmark_rows()
    if not rows:
        st.info("No finished demo runs in `library/` yet. Run a Demo library case on Analyze, or "
                "pin a server run into the Case library.", icon=":material/info:")
        return

    correct = sum(r["top"] == r["expected"] for r in rows)
    ui.stats([("target", f"{correct}/{len(rows)}", "Agent picked the true gene first"),
              ("route", f"{sum(r['steps'] for r in rows) / len(rows):.1f}", "Avg. agent steps"),
              ("coin", f"${sum(r['cost'] for r in rows) / len(rows):.3f}", "Avg. model cost")])

    st.markdown("#### Inspect one case")
    st.caption("Choose a demo — see ranks, whether the agent was right, then open the saved run.")
    labels = [r["case"] for r in rows]
    picked = st.radio("Demo case", labels, horizontal=True, label_visibility="collapsed",
                      key="benchmark_case")
    r = next(x for x in rows if x["case"] == picked)
    ok = r["top"] == r["expected"]
    c1, c2, c3 = st.columns(3)
    c1.metric("True gene (held out)", r["expected"])
    c2.metric("Agent's #1 pick", r["top"] or "—", delta="correct" if ok else "miss",
              delta_color="normal" if ok else "inverse")
    c3.metric("Rank: variants only → + phenotype",
              f"#{r['without'] or '?'} → #{r['with'] or '?'}")

    if r["without"] and r["with"]:
        if r["with"] < r["without"]:
            st.success(f"Phenotype + inheritance moved **{r['expected']}** from rank "
                       f"**{r['without']}** to **{r['with']}** — this is the point of the demo design.")
        elif r["with"] == 1:
            st.info(f"**{r['expected']}** was already #1 on variant scores; phenotype kept it there.")
        else:
            st.warning(f"**{r['expected']}** is still not #1 after phenotype (rank {r['with']}).")

    with st.expander("Short phenotype used in this demo", expanded=False):
        st.markdown(r["phenotype"][:600] + ("…" if len(r["phenotype"]) > 600 else ""))

    if st.button("Show the finished run for this case", type="primary",
                 icon=":material/description:", key="benchmark_open_run"):
        st.session_state["benchmark_show_id"] = r["id"]
    if st.session_state.get("benchmark_show_id") == r["id"]:
        st.divider()
        ui.label("Saved run", "check")
        show_run(r["run"])

    shift = [{"case": x["expected"], "without": x["without"], "with": x["with"]}
             for x in rows if x["with"] and x["without"]]
    if shift:
        st.markdown("#### All demos at a glance")
        st.caption("Grey = rank of the true gene using variant scores only. "
                   "Teal = after phenotype + inheritance. **1 is best** (left).")
        with st.container(border=True):
            ui.rank_shift(shift)

    with st.expander("Full table", expanded=False):
        st.dataframe(
            [{"Case": x["case"], "True gene": x["expected"], "Agent #1": x["top"],
              "Correct": "yes" if x["top"] == x["expected"] else "no",
              "Rank (variants only)": x["without"], "Rank (+ phenotype)": x["with"],
              "Model": x["model"], "Cost": f"${x['cost']:.3f}"} for x in rows],
            hide_index=True, width="stretch")
        st.caption("Reproduce offline with `python evaluate.py` (triage) or "
                   "`python evaluate.py --agent` (full agent).")


def page_method():
    ui.page_header("How it works", "Method", "What runs, in what order, and where every number comes from.")
    ui.pipeline()
    left, right = st.columns([1.2, 1], gap="large")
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
BAM/CRAM may be attached for alignment context (header via optional pysam); RareDx does not call
variants from reads — a GRCh38 VCF or HGVS list is still required for triage.

**Report.** Tables come straight from the tools. Only the interpretation is written by the model, and
it is checked: variant IDs, HPO IDs, PMIDs and drug names that no tool returned are flagged.
""")
    with right, st.container(border=True):
        ui.label("Point scale and categories", "layers")
        ui.category_scale()
        st.caption("Variant points → Tavtigian 2020 categories (PMID 32720330). Gene score adds "
                   "two-hit, phenotype and inheritance points to the best variant.")

    ui.label("Evidence codes", "layers")
    st.dataframe(
        [
            {"Evidence": "Predicted LoF (PVS1)", "Points": "+4 / +2 / +1",
             "Notes": "MANE; last-exon / start_lost; downgrade if gene not LoF-constrained (oe_lof_upper / pLI)"},
            {"Evidence": "Absent or rare (PM2)", "Points": "+1", "Notes": "gnomAD v4"},
            {"Evidence": "REVEL missense (PP3/BP4)", "Points": "+4 to −4", "Notes": "Pejaver 2022"},
            {"Evidence": "SpliceAI (PP3/BP4 splice)", "Points": "+1 / −1",
             "Notes": "ClinGen SVI ≥0.2 / ≤0.1 Supporting; skipped if canonical splice already has PVS1"},
            {"Evidence": "Same-residue pathogenic (PM5)", "Points": "+2", "Notes": "ClinVar"},
            {"Evidence": "ClinVar assertion", "Points": "±1 / ±2 / ±4", "Notes": "By review stars; not ACMG PP5"},
            {"Evidence": "Too common (BS1/BA1)", "Points": "−4 / −8", "Notes": "LoF uses tighter BS1 (0.1%)"},
            {"Evidence": "Healthy homozygotes (BS2)", "Points": "−2", "Notes": "gnomAD v4"},
            {"Evidence": "Two hits / unphased", "Points": "+2",
             "Notes": "two_hits vs two_hits_unphased — hets warn cis/trans unknown"},
            {"Evidence": "Phenotype (PP4_heuristic)", "Points": "+4 / +2", "Notes": "RareDx heuristic, not ACMG PP4"},
            {"Evidence": "Inheritance heuristic", "Points": "−3", "Notes": "Carrier-like vs recessive disease"},
        ],
        hide_index=True,
        width="stretch",
        column_config={
            "Evidence": st.column_config.TextColumn("Evidence", width="medium"),
            "Points": st.column_config.TextColumn("Points", width="small"),
            "Notes": st.column_config.TextColumn("Notes", width="large"),
        },
    )
    st.caption("Phenotype and inheritance codes are RareDx research heuristics. PVS1 never reaches Very Strong "
               "without curated gene mechanism. SpliceAI: ClinGen SVI Supporting weight (PMID 37352813).")
    st.info("Research-support tool: it ranks hypotheses for a specialist to examine. It does not make a "
            "diagnosis and does not give treatment advice.", icon=":material/info:")


PAGES = {"Analyze": page_analyze, "Case library": page_library, "Benchmark": page_benchmark,
         "Method": page_method}
with st.sidebar:
    ui.sidebar_brand()
    page = st.radio("Page", list(PAGES), label_visibility="collapsed")
    st.divider()
    st.markdown(
        "**Quick path:** Analyze → Demo library → Run RareDx.  \n"
        "Own data: Compose a case. Past runs: Case library."
    )
    st.divider()
    ui.sidebar_sources(SOURCES)
    st.caption("Research support only. Not for clinical decisions.")
PAGES[page]()
