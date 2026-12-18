# Demo cases

**Synthetic cases, not real patients.** Each case uses one shared background of real
ClinVar variants plus the case's real pathogenic variant(s), "spiked in". This is the
usual way variant-prioritisation tools are tested. Phenotype texts are textbook-style
summaries.

| Case | Expected gene | Inheritance | Spiked-in ClinVar record(s) |
|---|---|---|---|
| `mva1_bub1b` | BUB1B | autosomal recessive (two variants) | VCV000006760, VCV000006768 |
| `dravet_scn1a` | SCN1A | autosomal dominant (one missense) | VCV004292082 |
| `rett_mecp2` | MECP2 | X-linked (female, heterozygous) | VCV002505626 |

The shared background (`build_demo_cases.py` lists every ClinVar ID):
- 13 benign missense and 15 benign intronic/synonymous variants (ClinVar, 2+ review stars)
- 3 **carrier** variants: real pathogenic variants in recessive genes (PAH, CFTR, GJB2), one copy
  each, as in any healthy genome. They are the hard decoys: their variant scores are as high
  as the true cause, so only phenotype and inheritance can tell them apart.

No coordinate was typed by hand. Each ClinVar record's RefSeq HGVS goes through Ensembl VEP,
which returns the GRCh38 VCF representation. To rebuild: `python demo_case/build_demo_cases.py`

`expected_gene` in `case.json` is used only for evaluation and is never shown to the agent.
