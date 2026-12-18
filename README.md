**Live app:** [https://raredx-agent.streamlit.app](https://raredx-agent.streamlit.app)

# RareDx Agent

A research-support agent for **rare-disease Mendelian variant interpretation**.

You give it a clinical phenotype and called variants. It ranks candidate genes with transparent
ACMG-inspired evidence, pulls literature and therapy hypotheses from public databases, and checks
that the model does not invent identifiers.

> **Not a diagnosis.** Outputs must be reviewed by a qualified clinical geneticist.

---

## In the app

| Page / mode | What it is |
|---|---|
| **Demo library** (Analyze, default) | Three synthetic cases in `demo_case/` (SCN1A, MECP2, BUB1B). One-click demos — no upload required. |
| **Compose a case** (Analyze) | Your own phenotype + GRCh38 VCF/HGVS (optional CNV / BAM). The researcher path for real files. |
| **Case library** | Finished agent runs (`library/` + server runs). Reopen without re-running. Uploads stay private. |
| **Benchmark** | Scorecard for Demo library cases: did phenotype lift the planted gene, and did the agent pick it? Pick a case → open its saved run. |
| **Method** | Clickable 5-step pipeline + evidence-code table (PVS1, SpliceAI, heuristics, …). |

**Quick path for judges / first visit:** Analyze → Demo library → Run RareDx (up to **5 runs** per browser session).

These demos are **not** a blind evaluation set. They are known-answer walkthroughs. A separate
held-out pack (if used for scoring) stays outside this public app.

---

## What it does

1. **Phenotype** — free text → verified HPO terms (Monarch)
2. **Triage** — VEP → gnomAD (+ constraint) → ClinVar → deterministic scores (no LLM)
3. **Match** — gene–disease phenotype + inheritance; optional PanelApp prior
4. **Investigate** — Grok chooses tools (literature, therapy, deeper evidence)
5. **Report** — grounded `finish_report`; inventable IDs/PMIDs/drugs flagged

Optional inputs: multi-sample **trio** VCF, **CNV BED**, **BAM/CRAM** (alignment header/context —
triage still needs a VCF or HGVS list; RareDx does not call variants from reads).

After a run, **At a glance** surfaces why the top gene won (including unphased two-het warnings).

---

## Scoring (research ranking, not clinical ACMG)

Transparent points in `scoring.py` / Method page. Highlights:

| Area | Behaviour |
|---|---|
| **PVS1** | Strong on MANE; downgrade for last-exon / NMD escape, `start_lost`, non-MANE, or gene **not** LoF-constrained (gnomAD oe_lof_upper / pLI). Never Very Strong without curated mechanism. |
| **SpliceAI** | ClinGen SVI Supporting: PP3 ≥ 0.2, BP4 ≤ 0.1; skipped if canonical splice already has PVS1. |
| **Frequency** | Predicted LoF uses tighter BS1 (0.1%) than other consequences. |
| **Two hits** | Homo/hemi → `two_hits`; two hets → `two_hits_unphased` (cis/trans unknown). |
| **Phenotype / inheritance** | `PP4_heuristic` / `inheritance_heuristic` — RareDx thresholds, not published ACMG PP4. |

Transcript preference: **MANE Select**, then Ensembl canonical (VEP).

---

## Accepted genetic inputs

| Input | Role |
|---|---|
| **VCF / VCF.gz** (GRCh38) | Primary variant calls |
| **HGVS / chrom-pos-ref-alt** list | Same, one variant per line |
| **CNV BED/TSV** | Pre-called DEL/DUP → gene overlap |
| **Multi-sample VCF + trio roles** | De novo / segregation points |
| **BAM / CRAM** (+ `.bai` / `.crai`) | Context only; optional `pysam` header; **not used for calling** |
| Phenotype `.txt` / `.md` or typed notes | Clinical features |

Not supported as callers: FASTQ, BAM-only analysis, PLINK, 23andMe dumps, automatic GRCh37→38 lift-over.

---

## Repository map

| Path | Purpose |
|---|---|
| `app.py` | Streamlit UI (analyze / library / benchmark / method) |
| `ui.py` | Editorial light theme, pipeline, charts |
| `agent.py` | Grok tool loop + grounding checks |
| `pipeline.py` | Deterministic triage (+ gene constraint batch) |
| `scoring.py` | ACMG-inspired points + gene rank |
| `tools/` | VEP, gnomAD (+ constraint), ClinVar, phenotype, PubMed, Open Targets, PanelApp, ClinicalTrials, BAM, CNV |
| `demo_case/` | Demo library inputs |
| `library/` | Shared finished run JSONs |
| `tests/` | Offline unit tests |

---

## Architecture (short)

```
phenotype + VCF[/BAM][/CNV]
        │
        ▼
 Phenotype → Triage → Match ──► ranked genes
        │                           │
        └──── Investigate (Grok) ◄──┘
                  │
                  ▼
              Report (grounded)
```

Tool results are cached under `.cache/` so demos stay fast after one warm run.

---

## Therapy / repurposing

`find_therapy_options` combines:

- Open Targets (gene, disease, neighbors; LoF/GoF direction notes)
- PubMed + Europe PMC repurposing abstracts (drug name must appear in text)
- ClinicalTrials.gov (NCT + intervention grounding)

---

## For people extending this project

### Principles

- **Grounded claims.** Variant IDs, HPO IDs, PMIDs, NCT IDs, and drug names must come from tools.
- **Deterministic triage.** Hard rules stay in `scoring.py` / `pipeline.py`, not the LLM.
- **Privacy.** Paths are rewritten (`generic_file_name`); private uploads are deleted and unlisted.

### BAM / CRAM

- UI + case schema (`alignment_file`); agent sees header context via `_case_brief`.
- Optional `pysam`. **No BAM fixtures in CI** — `python -m tools.bam /path/to/sample.bam` only.

### Useful commands

```bash
python -m unittest discover tests -v
python evaluate.py                              # demo triage ranks (needs network/cache)
python -m tools.gnomad --gene SCN1A
python -m tools.pubmed --repurpose SCN1A "Dravet syndrome"
python agent.py demo_case/dravet_scn1a/case.json
```

### Deploy notes / how to start locally

Live app: [https://raredx-agent.streamlit.app](https://raredx-agent.streamlit.app)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# optional BAM/CRAM headers: pip install 'pysam>=0.22.0'
export XAI_API_KEY=...   # Grok / xAI
streamlit run app.py
```

- Streamlit Cloud: `XAI_API_KEY` in Secrets; never commit `.env`.
- Session run limit: **5** (`MAX_RUNS_PER_SESSION` in `app.py`).
- `maxUploadSize` in `.streamlit/config.toml` is raised for large VCF/BAM uploads.

---

## Licence / data

Public APIs: Ensembl, gnomAD, ClinVar/NCBI, Monarch, PanelApp, Open Targets, ClinicalTrials.gov,
Europe PMC. Demo variants in `demo_case/` are built from published ClinVar material — see
`demo_case/README.md`.
