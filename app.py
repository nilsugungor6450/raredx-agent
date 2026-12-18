"""RareDx Agent: a shared Streamlit workspace.

Pages: Analyze (run the agent live), Case library (shared analyses), Benchmark, How it works.
Run locally:  streamlit run app.py
On Streamlit Community Cloud the keys come from the app's Secrets (same names as in .env).
"""
import json
import os
import uuid
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import streamlit as st

ROOT = Path(__file__).resolve().parent
LIBRARY = ROOT / "library"   # curated runs, committed to git: everyone with the link sees them
RUNS = ROOT / "runs"         # runs made on this server (lost when a cloud app restarts)
UPLOADS = RUNS / "uploads"   # uploaded files, deleted right after the analysis
PRIVATE = RUNS / "private"   # uploaded cases' results, one folder per browser session, never listed
DEMO_CASES = sorted(ROOT.glob("demo_case/*/case.json"))
MAX_RUNS_PER_SESSION = 3     # protects the API budget of a public deployment
MODELS = {"grok-4.7 (most capable)": "grok-4.7",
          "grok-4.20 non-reasoning (cheaper)": "grok-4.20-0309-non-reasoning"}

st.set_page_config(page_title="RareDx Agent", page_icon="🧬", layout="wide")

# Streamlit Cloud: copy Secrets into environment variables, which llm.py and tools/ncbi.py read.
try:
    for key in ("XAI_API_KEY", "XAI_BASE_URL", "XAI_MODEL", "NCBI_API_KEY"):
        if key in st.secrets:
            os.environ.setdefault(key, str(st.secrets[key]))
except Exception:  # no secrets.toml locally: .env is used instead
    pass

import report  # noqa: E402  (imported after the secrets are in place)
from agent import generic_file_name, load_case, run_agent, save_run  # noqa: E402


def session_id():
    """Random ID for this browser session (keeps uploaded cases private to it)."""
    return st.session_state.setdefault("session_id", uuid.uuid4().hex[:12])


# --- loading saved runs ---------------------------------------------------------------
def as_run(data):
    """A saved run (JSON) in the shape report.py expects."""
    defaults = {"triage": None, "extra": {}, "hpo_terms": [], "therapy": {}, "literature": {},
                "steps": [], "final": None, "warnings": [], "usage": {}}
    return SimpleNamespace(**{**defaults, **data})


def saved_runs():
    """(label, path, shared?) for every saved run, newest first."""
    items = []
    for folder, shared in ((LIBRARY, True), (RUNS, False)):
        for path in folder.glob("*.json"):
            try:
                data = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            top = ((data.get("final") or {}).get("candidates") or [{}])[0].get("gene", "unfinished")
            items.append({"path": path, "shared": shared, "created": data.get("created", ""),
                          "title": data["case"].get("title", path.stem), "top": top,
                          "model": (data.get("usage") or {}).get("model", "?")})
    return sorted(items, key=lambda i: i["created"], reverse=True)


# --- rendering --------------------------------------------------------------------------
def show_event(event, box):
    """One live step of the agent, written into the status box."""
    with box:
        if event["type"] == "tool":
            args = ", ".join(f"{k}={v}" for k, v in event["args"].items())
            st.markdown(f"**Step {event['step']} · `{event['tool']}`**" + (f"  ({args[:120]})" if args else ""))
            st.caption(f"Why: {event['reason']}")
            st.markdown(f"→ {event['summary']}" + ("  *(from cache)*" if event.get("llm_cached") else ""))
        elif event["type"] == "message":
            with st.expander(f"Step {event['step']} · agent note", expanded=False):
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
            "ClinVar": f"{c['classification']} ({c['stars']}*)" if c.get("ok") and c.get("found") else "not in ClinVar",
            "Gene-level evidence": ", ".join(f"{e['code']} {e['points']:+d}" for e in g["gene_evidence"]) or "-",
        })
    st.dataframe(rows, hide_index=True, use_container_width=True)


def evidence_tab(triage):
    for g in triage["genes"][:3]:
        with st.expander(f"{g['gene']} (gene score {g['score']})", expanded=g is triage["genes"][0]):
            for e in g["gene_evidence"]:
                st.markdown(f"- **{e['code']} {e['points']:+d}**: {e['reason']}")
            for v in g["variants"][:3]:
                st.markdown(f"**{v['hgvs']}** ({v['protein'] or 'no protein change'}, {v['zygosity'] or '?'}): "
                            f"**{v['points']} points**, {v['category']}")
                for e in v["evidence"]:
                    src = f"[{e['source']}]({e['source']})" if str(e["source"]).startswith("http") else e["source"]
                    st.markdown(f"- `{e['code']} {e['points']:+d}` {e['reason']} *({src})*")


def show_run(data):
    run = as_run(data)
    case, final, triage, usage = run.case, run.final, run.triage, run.usage
    st.subheader(case.get("title", case.get("id")))
    st.markdown(f"**Phenotype:** {case['phenotype']}")
    if run.hpo_terms:
        st.markdown("**HPO terms (verified):** " + " · ".join(
            f"[{t['id']}](https://hpo.jax.org/browse/term/{t['id']}) {t['name']}" for t in run.hpo_terms))
    for w in run.warnings:
        st.warning(w)

    if final and final.get("candidates"):
        top = final["candidates"][0]
        st.success(f"**Most likely candidate: {top['gene']}** · phenotype fit: {top.get('phenotype_fit')} · "
                   f"{', '.join(top.get('variant_ids', []))}")
        st.markdown(final.get("summary", ""))
    else:
        st.error("The agent did not finish this case.")

    cols = st.columns(4)
    if triage:
        cols[0].metric("Variants in file", triage["counts"]["variants_in_file"])
        cols[1].metric("Candidates scored", triage["counts"]["candidates"])
    cols[2].metric("Agent steps", len(run.steps))
    cols[3].metric("Est. LLM cost", f"${usage.get('cost_usd', 0):.3f}", help=f"model {usage.get('model')}")

    tabs = st.tabs(["Candidates", "Evidence", "Literature", "Therapy hypotheses", "Agent steps", "Full report"])
    with tabs[0]:
        if triage:
            candidates_table(triage)
            st.caption("Deterministic, transparent scoring. The agent's interpretation is in the summary above.")
    with tabs[1]:
        if triage:
            evidence_tab(triage)
    with tabs[2]:
        st.markdown("\n".join(report._literature_section((final or {}).get("key_publications") or [],
                                                         run.literature)) or "_No literature step in this run._")
    with tabs[3]:
        st.markdown("\n".join(report._therapy_section((final or {}).get("therapy_hypotheses") or [],
                                                      run.therapy)))
    with tabs[4]:
        st.dataframe([{"Step": s["step"], "Tool": s["tool"], "Why": s["reason"], "Result": s["summary"],
                       "Seconds": s.get("seconds")} for s in run.steps], hide_index=True, use_container_width=True)
    with tabs[5]:
        markdown = report.build_report(run)
        c1, c2 = st.columns(2)
        c1.download_button("Download report (.md)", markdown, file_name=f"{case.get('id', 'case')}_report.md")
        c2.download_button("Download full run (.json)", json.dumps(data, default=str),
                           file_name=f"{case.get('id', 'case')}_run.json",
                           help="Share this file: anyone can open it in the Case library.")
        st.markdown(markdown)


# --- pages ------------------------------------------------------------------------------
def page_analyze():
    st.title("🧬 RareDx Agent")
    st.caption("From a patient's variants and phenotype to ranked candidate genes, evidence and therapy "
               "hypotheses. Every claim traces back to a public database. Research support, not a diagnosis.")

    source = st.radio("Input", ["Demo case", "Upload your own"], horizontal=True)
    if source == "Demo case":
        cases = {load_case(p)["title"]: p for p in DEMO_CASES}
        case = load_case(cases[st.selectbox("Case", list(cases))])
        case.pop("hpo_terms", None)  # the agent maps the phenotype itself
        st.info(f"**Phenotype:** {case['phenotype']}")
        st.caption("Synthetic spike-in case built from real ClinVar records (not a real patient).")
    else:
        st.warning("Do not upload identifiable patient data: variants are sent to public APIs "
                   "(Ensembl, gnomAD, NCBI, Monarch, Open Targets) and the phenotype text to the LLM "
                   "provider (xAI). Your analysis stays private to this browser session and is not "
                   "listed in the Case library; download the run file to keep it.")
        upload = st.file_uploader("Variant file (VCF on GRCh38, or one HGVS / chrom-pos-ref-alt per line)",
                                  type=["vcf", "gz", "txt"])
        phenotype = st.text_area("Phenotype (free text, English)", placeholder="Sex: female. 4-year-old girl with ...")
        if not upload or not phenotype.strip():
            st.stop()
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        folder = UPLOADS / f"{session_id()}-{stamp}"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / generic_file_name(upload.name)  # the original file name is never stored
        path.write_bytes(upload.getvalue())
        case = {"id": f"upload-{stamp}", "title": f"Uploaded case ({stamp})", "private": True,
                "phenotype": phenotype.strip(), "variants_file": str(path)}

    model = MODELS[st.selectbox("Model", list(MODELS))]
    used = st.session_state.get("runs_used", 0)
    if st.button("Run the agent", type="primary", disabled=used >= MAX_RUNS_PER_SESSION):
        st.session_state["runs_used"] = used + 1
        with st.status("The agent is working: it decides which tool to call next...", expanded=True) as status:
            box = st.container()
            try:
                run = run_agent(case, on_event=lambda e: show_event(e, box), model=model)
            finally:
                if case.get("private"):  # do not keep the uploaded file on the server
                    Path(case["variants_file"]).unlink(missing_ok=True)
            # uploaded cases go to a per-session folder that the Case library never lists
            path = save_run(run, PRIVATE / session_id() if case.get("private") else RUNS)
            label = (f"Done: {run.usage['llm_calls']} LLM calls ({run.usage['cached_calls']} from cache), "
                     f"est. ${run.usage['cost_usd']:.3f}")
            status.update(label=label, state="complete" if run.final else "error", expanded=False)
        st.session_state["current_run"] = str(path)
    if used >= MAX_RUNS_PER_SESSION:
        st.caption(f"Run limit for this session reached ({MAX_RUNS_PER_SESSION}). Browse the Case library instead.")

    if st.session_state.get("current_run"):
        st.divider()
        show_run(json.loads(Path(st.session_state["current_run"]).read_text()))


def page_library():
    st.title("📚 Case library")
    st.caption("Shared analyses. Curated runs live in the repository's `library/` folder, so everyone with the "
               "link sees the same cases; new runs on this server are listed too.")
    shared_file = st.file_uploader("Open a run file someone shared with you (.json)", type=["json"])
    if shared_file:
        show_run(json.loads(shared_file.getvalue()))
        return
    items = saved_runs()
    if not items:
        st.info("No saved runs yet. Run a case on the Analyze page.")
        return
    labels = [f"{'📌 ' if i['shared'] else ''}{i['title']} · top gene {i['top']} · {i['model']} · {i['created']}"
              for i in items]
    choice = items[labels.index(st.selectbox("Saved runs (📌 = shared library)", labels))]
    if not choice["shared"] and st.button("Add this run to the shared library"):
        target = LIBRARY / choice["path"].name
        LIBRARY.mkdir(exist_ok=True)
        target.write_text(choice["path"].read_text())
        st.success(f"Copied to {target.relative_to(ROOT)}. Commit and push it to share it with your team.")
    show_run(json.loads(choice["path"].read_text()))


def page_benchmark():
    st.title("📊 Benchmark")
    st.markdown("Each demo case hides one real pathogenic ClinVar variant (the cause) in a background of real "
                "benign variants **plus three real carrier variants** in recessive genes (PAH, CFTR, GJB2). "
                "The carriers score as high as the cause, so only phenotype and inheritance can separate them.")
    rows = []
    library = [i for i in saved_runs() if i["shared"]]
    for path in DEMO_CASES:
        case = json.loads(path.read_text())
        run = next((json.loads(i["path"].read_text()) for i in library
                    if json.loads(i["path"].read_text())["case"]["id"] == case["id"]), None)
        if not run:
            continue
        genes = [g["gene"] for g in (run.get("triage") or {}).get("genes", [])]
        top = ((run.get("final") or {}).get("candidates") or [{}])[0].get("gene")
        rows.append({"Case": case["title"], "Expected gene": case["expected_gene"],
                     "Agent's #1": top, "Correct": "✅" if top == case["expected_gene"] else "❌",
                     "Rank in scoring (with phenotype)": genes.index(case["expected_gene"]) + 1
                     if case["expected_gene"] in genes else None,
                     "Model": run["usage"].get("model"), "Est. cost": f"${run['usage'].get('cost_usd', 0):.3f}"})
    if rows:
        st.dataframe(rows, hide_index=True, use_container_width=True)
        st.metric("Expected gene ranked #1 by the agent", f"{sum(r['Correct'] == '✅' for r in rows)}/{len(rows)}")
    st.markdown("Without phenotype, the scoring alone puts SCN1A at #3 and MECP2 at #4 (carriers on top). "
                "Reproduce everything with `python evaluate.py --agent`.")


def page_how():
    st.title("⚙️ How it works")
    st.markdown("""
**1. Map the phenotype**: the agent turns the clinical text into HPO terms, each verified by the Monarch API.
**2. Triage the whole file** (deterministic, no LLM): Ensembl VEP annotates every variant; protein-affecting
candidates get gnomAD frequency and ClinVar significance; each gene's diseases are compared with the patient's
phenotype (Monarch semantic similarity) and inheritance is checked against zygosity.
**3. Investigate**: the agent (Grok) decides which candidates to inspect and which tools to call.
**4. Literature and therapy**: PubMed (papers cited in ClinVar, gene + disease) and Open Targets (drugs for the
gene and its disease, with a warning when a drug inhibits a gene whose loss causes the disease).
**5. Report**: tables come straight from the tools; only the interpretation is written by the LLM, and it is checked:
variant IDs, HPO IDs, PMIDs and drug names the tools never returned are flagged.

| Evidence | Points | Source |
|---|---|---|
| Predicted loss of function (PVS1, applied at Strong) | +4 | Ensembl VEP |
| Absent / rare in gnomAD (PM2_Supporting) | +1 | gnomAD v4 |
| REVEL missense score (PP3 / BP4) | +4 ... -4 | Pejaver 2022 thresholds |
| Different pathogenic missense at the same residue (PM5) | +2 | ClinVar |
| ClinVar assertion, weighted by review stars | ±1 / ±2 / ±4 | ClinVar |
| Too common (BS1 / BA1) | -4 / -8 | gnomAD v4 |
| Healthy homozygotes (BS2, moderate) | -2 | gnomAD v4 |
| Two hits in a gene (recessive fit) | +2 | VCF genotype |
| Best phenotype match among candidates | +4 / +2 | Monarch / HPO |
| One heterozygous hit, recessive disease (carrier-like) | -3 | Monarch inheritance |

Point scale: Tavtigian 2020 (PMID 32720330). Phenotype and inheritance points are our own heuristic.
**Research-support tool, not a diagnosis.**
""")


PAGES = {"Analyze": page_analyze, "Case library": page_library, "Benchmark": page_benchmark,
         "How it works": page_how}
with st.sidebar:
    st.markdown("## 🧬 RareDx Agent")
    page = st.radio("Page", list(PAGES), label_visibility="collapsed")
    st.divider()
    st.caption("Ensembl VEP · gnomAD · ClinVar · HPO/Monarch · PubMed · Open Targets · Grok (xAI)")
    st.caption("Research support only. Not for clinical decisions.")
PAGES[page]()
