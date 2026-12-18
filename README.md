**Live app:** [https://raredx-agent.streamlit.app](https://raredx-agent.streamlit.app)

# RareDx Agent

A research-support agent for **rare-disease Mendelian variant interpretation**.

You give it a clinical phenotype and called variants. It ranks candidate genes with transparent
ACMG-inspired evidence, pulls literature and therapy hypotheses from public databases, and checks
that the model does not invent identifiers.

> **Not a diagnosis.** Outputs must be reviewed by a qualified clinical geneticist.

---

## In the app (for demos)

| Page / mode | What it is |
|---|---|
| **Demo library** (Analyze, default) | Three synthetic cases in `demo_case/` (SCN1A, MECP2, BUB1B). Default start so demos and first-time users never hit an empty upload form. |
| **Compose a case** (Analyze) | Your own phenotype + GRCh38 VCF/HGVS (optional CNV / BAM). The path a bioinformatics researcher uses on real files. |
| **Case library** | Browse **finished agent runs** (`library/` + server runs). Reopen results without re-running the model. Uploads stay private and unlisted. |

These demos are **not** a blind evaluation set. They are known-answer walkthroughs for demos and UI smoke checks. A separate held-out case pack (if used for scoring) lives outside this public app so demo shortcuts and evaluation inputs stay distinct.

---

## What it does

1. Maps free-text phenotype → verified HPO terms (Monarch)
2. Triages every variant (VEP → gnomAD → ClinVar → scored ranking)
3. Matches gene diseases to the patient (phenotype + inheritance)
4. Lets Grok investigate with tools (literature, Open Targets, trials, …)
5. Writes a report where tables come from tools; LLM text is validated

Optional inputs: multi-sample **trio** VCF, **CNV BED**, **BAM/CRAM** (alignment header/context —
triage still needs a VCF or HGVS list; RareDx does not call variants from reads).

---

## Accepted genetic inputs

| Input | Role |
|---|---|
| **VCF / VCF.gz** (GRCh38) | Primary variant calls |
| **HGVS / chrom-pos-ref-alt** list | Same, one variant per line |
| **CNV BED/TSV** | Pre-called DEL/DUP → gene overlap |
| **Multi-sample VCF + trio roles** | De novo / segregation points |
| **BAM / CRAM** (+ `.bai` / `.crai`) | Accepted for context; header via optional `pysam`; **not used for calling** |
| Phenotype `.txt` / `.md` or typed notes | Clinical features |

Not supported as callers: FASTQ, BAM-only analysis, PLINK, 23andMe dumps, automatic GRCh37→38 lift-over.

---

## Repository map

| Path | Purpose |
|---|---|
| `app.py` | Streamlit UI (compose / demo / library / benchmark / method) |
| `ui.py` | Editorial light theme, SVG, charts |
| `agent.py` | Grok tool loop + grounding checks |
| `pipeline.py` | Deterministic triage |
| `scoring.py` | ACMG-inspired points + gene rank |
| `tools/` | VEP, gnomAD, ClinVar, phenotype, PubMed, Open Targets, PanelApp, ClinicalTrials, BAM, CNV |
| `demo_case/` | Demo library inputs (synthetic known-gene cases for easy demos) |
| `library/` | Case library: committed finished run JSONs (reopen without re-running) |
| `tests/` | Offline unit tests |

---

## Architecture (short)

```
phenotype + VCF[/BAM][/CNV]
        │
        ▼
 map HPO ──► triage (no LLM) ──► ranked genes
        │                           │
        └──── agent tools ◄─────────┘
                  │
                  ▼
         finish_report (grounded)
```

Tool results are cached under `.cache/` so demos keep working offline after one warm run.

---

## Therapy / repurposing

`find_therapy_options` combines:

- Open Targets (disease-level, gene-level, neighbors; LoF/GoF direction notes)
- PubMed + Europe PMC repurposing abstracts (drug name must appear in text)
- ClinicalTrials.gov (NCT + intervention grounding)

---

## For people extending this project

### Principles

- **Grounded claims.** Variant IDs, HPO IDs, PMIDs, NCT IDs, and drug names must come from tools.
  Prefer tightening validators in `agent.py` over prompt-only fixes.
- **Deterministic triage.** Scoring lives in `scoring.py` / `pipeline.py`. Do not move hard rules into
  the LLM.
- **Privacy.** Uploaded paths are rewritten before the model sees them (`generic_file_name`). Private
  uploads are deleted after the run and never listed in the Case library.

### BAM / CRAM

- Supported in the UI and case schema (`alignment_file`). The agent is told when an alignment is
  present (`_case_brief` + system prompt).
- `tools/bam.py` inspects headers when `pysam` is installed; without it, the file is still accepted.
- **Do not add BAM fixtures or CI tests** that open real BAM/CRAM files — keep the offline suite free
  of large binaries. Manual check only: `python -m tools.bam /path/to/sample.bam`.

### Useful commands

```bash
python -m unittest discover tests -v
python -m tools.pubmed --repurpose SCN1A "Dravet syndrome"
python agent.py demo_case/dravet_scn1a/case.json
```

### Deploy notes / how to start locally

Live app: [https://raredx-agent.streamlit.app](https://raredx-agent.streamlit.app)

To run from this repo:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# optional BAM/CRAM headers: pip install 'pysam>=0.22.0'
export XAI_API_KEY=...   # Grok / xAI
streamlit run app.py
```

- Streamlit Cloud: put `XAI_API_KEY` in app Secrets; never commit `.env`.
- `maxUploadSize` in `.streamlit/config.toml` is raised for large VCF/BAM uploads.

---

## Licence / data

Public APIs: Ensembl, gnomAD, ClinVar/NCBI, Monarch, PanelApp, Open Targets, ClinicalTrials.gov,
Europe PMC. Demo variants in `demo_case/` are built from published ClinVar material — see
`demo_case/README.md`.
