# RareDx Agent

A research-support agent for **rare-disease Mendelian variant interpretation**.

You give it a clinical phenotype and called variants. It ranks candidate genes with transparent
ACMG-inspired evidence, pulls literature and therapy hypotheses from public databases, and checks
that the model does not invent identifiers.

> **Not a diagnosis.** Outputs must be reviewed by a qualified clinical geneticist.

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

Demo upload pairs (if present next to this repo): `../datasets/upload_samples/`  
Blind benchmark (16 cases): `../datasets/inputs/` + `../datasets/answer_keys/`

---

## Quick start

```bash
cd raredx-agent
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Optional: BAM/CRAM header metadata
# pip install 'pysam>=0.22.0'

export XAI_API_KEY=...   # Grok / xAI

streamlit run app.py
```

CLI on one case:

```bash
python agent.py demo_case/dravet_scn1a/case.json
python evaluate.py                  # demo triage ranks
python evaluate.py --datasets       # blind set triage (../datasets/inputs)
```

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
| `demo_case/` | Three synthetic demos with known genes |
| `library/` | Shared finished runs (git) |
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
- **Blind benchmarks.** Prefer small PRs. Do not tune scoring against `datasets/answer_keys/` with the
  keys open in context.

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
```

### Deploy notes

- Streamlit Cloud: put `XAI_API_KEY` in app Secrets; never commit `.env`.
- `maxUploadSize` in `.streamlit/config.toml` is raised for large VCF/BAM uploads.

---

## Licence / data

Public APIs: Ensembl, gnomAD, ClinVar/NCBI, Monarch, PanelApp, Open Targets, ClinicalTrials.gov,
Europe PMC. Demo and dataset variants are built from published ClinVar / phenopacket-store / GIAB
material — see `demo_case/README.md` and `../datasets/README.md` when that sibling repo is present.
