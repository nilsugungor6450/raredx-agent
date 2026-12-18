"""The RareDx agent: Grok decides which tool to call next; we run it and log every step.

Run:  python agent.py demo_case/mva1_bub1b/case.json
      python agent.py --vcf tests/data/parser_test.vcf --phenotype "microcephaly, growth delay"
Cheap development run: XAI_MODEL=grok-4.20-0309-non-reasoning python agent.py ...
"""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import llm
from pipeline import triage
from scoring import score_variant
from tools.clinvar import lookup_variant
from tools.gnomad import get_frequency
from tools.clinicaltrials import intervention_names, known_nct_ids, search_trials
from tools.europepmc import repurposing_search as europepmc_repurposing
from tools.opentargets import therapy_options
from tools.phenotype import map_phenotype, match_gene
from tools.pubmed import drug_mentioned_in_corpus, find_literature, find_repurposing_literature
from tools.vcf import read_variants
from tools.vep import annotate_variant

MAX_STEPS = 10
TOP_GENES_SHOWN = 5
RUNS_DIR = Path(__file__).resolve().parent / "runs"

SYSTEM_PROMPT = """You are RareDx, a research assistant for rare-disease variant interpretation.
You get a patient case (phenotype + genetic files) and tools. Work like a careful clinical geneticist.
Accepted inputs the product supports: GRCh38 VCF/VCF.gz, HGVS or chrom-pos-ref-alt lists, CNV BED/TSV,
multi-sample VCF with trio roles, and BAM/CRAM alignments (header/context only — triage uses called
variants from a VCF or HGVS list, not reads from the BAM).
1. Pick the 4-8 most specific clinical features from the phenotype text and call map_phenotype_to_hpo
   with SHORT phrases (1-4 words, e.g. "febrile seizure", "ataxia"). Keep only terms that match.
2. Call triage_variants with HPO IDs copied exactly from map_phenotype_to_hpo (unverified IDs are
   rejected). It annotates, filters and scores the whole file, matches
   each candidate gene's diseases to the phenotype, and checks inheritance against zygosity.
3. Inspect the strongest candidates (usually 2-4 calls): get_variant_evidence for variant-level
   evidence, get_gene_phenotype_match for the gene's diseases, similarity scores and inheritance.
4. Use check_variant only for a variant that is NOT in the file (e.g. mentioned in the case text).
5. For the most likely candidate gene, call find_literature (PubMed; pass the matching disease name)
   and find_therapy_options (Open Targets + PubMed repurposing scan). You may call both in the same turn.
6. Call finish_report with the ranked candidates, key publications and therapy hypotheses.
Publications: cite ONLY PMIDs returned by find_literature or find_therapy_options, and claim nothing
beyond the paper's title/abstract.
Therapy hypotheses come from find_therapy_options only, in this order of preference:
  (a) approved / late-stage Open Targets disease-level drugs;
  (b) literature-suggested: drug name MUST appear in a returned abstract/title; set level
      "literature-suggested" and put the supporting PMID in pmid;
  (c) trial-suggested: drug MUST be an intervention in a returned ClinicalTrials.gov study;
      set level "trial-suggested" and put the NCT ID in nct_id;
  (d) pathway-neighbor: drugs on Open Targets neighbor genes (same disease association);
      set level "pathway-neighbor" and name the neighbor gene in the rationale;
  (e) Open Targets gene-level drugs;
  (f) pathway context when nothing else exists.
A drug with a direction_caution is NOT a therapy hypothesis: list it with level
"caution: may act in the wrong direction". Respect LoF vs GoF notes from the tool.
These are research hypotheses, not treatment advice.
Do not write a long message before finish_report: put your conclusions into finish_report itself.
Rules:
- Every factual claim must come from a tool result. Cite variant IDs, evidence codes and ClinVar IDs.
  Never invent identifiers, frequencies, diseases or publications. If data is missing, say so.
- If you use medical knowledge that no tool returned (e.g. typical features of a disease), mark it
  explicitly as "background knowledge (not verified by a tool)".
- Never call the result a diagnosis: say "most likely candidate". Points are a transparent
  ACMG-inspired research ranking, not a clinical classification.
- In every tool call, fill "reason" with one short sentence: why this call, now.
- Be economical: never repeat a call with the same arguments."""


def _tool(name, description, properties, required):
    props = {"reason": {"type": "string", "description": "One short sentence: why you call this tool now."},
             **properties}
    return {"type": "function", "name": name, "description": description,
            "parameters": {"type": "object", "properties": props, "required": ["reason", *required]}}


TOOLS = [
    _tool("map_phenotype_to_hpo",
          "Map clinical feature phrases to verified Human Phenotype Ontology (HPO) terms.",
          {"phrases": {"type": "array", "items": {"type": "string"},
                       "description": "Short clinical features, e.g. ['microcephaly', 'febrile seizures']"}},
          ["phrases"]),
    _tool("triage_variants",
          "Annotate every variant in the patient's file (Ensembl VEP), keep protein-affecting candidates, "
          "add population frequency (gnomAD) and clinical significance (ClinVar), score them, match candidate "
          "genes' diseases to the patient's HPO terms (Monarch) and rank genes.",
          {"hpo_ids": {"type": "array", "items": {"type": "string"},
                       "description": "Patient HPO IDs from map_phenotype_to_hpo, e.g. ['HP:0000252']"}},
          ["hpo_ids"]),
    _tool("get_gene_phenotype_match",
          "A candidate gene's causal diseases (Monarch), each with mode of inheritance and phenotype "
          "similarity to the patient. Use after triage_variants.",
          {"gene": {"type": "string", "description": "Gene symbol, e.g. BUB1B"}}, ["gene"]),
    _tool("get_variant_evidence",
          "Full evidence for one candidate from the triage: every scoring reason with its source, "
          "frequency, in-silico scores, ClinVar classification and conditions.",
          {"variant_id": {"type": "string", "description": "e.g. 15-40176672-C-T"}}, ["variant_id"]),
    _tool("check_variant",
          "Annotate, look up and score ONE variant that is not in the patient's file.",
          {"variant": {"type": "string", "description": "HGVS (NM_...:c....) or chrom-pos-ref-alt"}},
          ["variant"]),
    _tool("find_literature",
          "PubMed evidence for a candidate gene: papers ClinVar submitters cited for its variant(s), papers "
          "mentioning the protein change, and the most relevant papers on the gene + disease (titles only).",
          {"gene": {"type": "string", "description": "Gene symbol of a triaged candidate"},
           "disease": {"type": "string", "description": "Matching disease name, e.g. 'Dravet syndrome'"}},
          ["gene"]),
    _tool("find_therapy_options",
          "Therapy / drug-repurposing for a candidate gene. Combines Open Targets (gene, disease, "
          "neighbor-gene drugs; LoF/GoF direction), PubMed + Europe PMC repurposing abstracts, and "
          "ClinicalTrials.gov interventional studies. Literature/trial drugs only when grounded in "
          "returned text or NCT interventions.",
          {"gene": {"type": "string", "description": "Gene symbol of a triaged candidate, e.g. SCN1A"},
           "disease": {"type": "string", "description": "Matching disease name, e.g. 'Dravet syndrome'"}},
          ["gene"]),
    _tool("finish_report",
          "Finish with the ranked conclusion. Only cite facts that came from tool results.",
          {"summary": {"type": "string", "description": "3-5 sentences: most likely genetic cause and why."},
           "candidates": {"type": "array", "description": "Ranked candidates, best first (max 5).",
                          "items": {"type": "object", "properties": {
                              "gene": {"type": "string"},
                              "variant_ids": {"type": "array", "items": {"type": "string"}},
                              "assessment": {"type": "string", "description": "Evidence-based assessment."},
                              "phenotype_fit": {"type": "string", "enum": ["strong", "partial", "weak", "unknown"]}},
                              "required": ["gene", "variant_ids", "assessment", "phenotype_fit"]}},
           "key_publications": {"type": "array",
                                "description": "Up to 5 PMIDs from find_literature or find_therapy_options.",
                                "items": {"type": "object", "properties": {
                                    "pmid": {"type": "string"},
                                    "relevance": {"type": "string", "description": "Why it matters, based on its title."}},
                                    "required": ["pmid", "relevance"]}},
           "therapy_hypotheses": {"type": "array", "description": "Drugs from find_therapy_options only.",
                                  "items": {"type": "object", "properties": {
                                      "drug": {"type": "string"},
                                      "level": {"type": "string", "enum": [
                                          "disease-level", "acts on the gene", "literature-suggested",
                                          "trial-suggested", "pathway-neighbor", "pathway context",
                                          "caution: may act in the wrong direction"]},
                                      "stage": {"type": "string"},
                                      "pmid": {"type": "string",
                                               "description": "Required for literature-suggested."},
                                      "nct_id": {"type": "string",
                                                 "description": "Required for trial-suggested (e.g. NCT01234567)."},
                                      "rationale": {"type": "string"},
                                      "caution": {"type": "string"}},
                                      "required": ["drug", "level", "rationale"]}},
           "limitations": {"type": "string", "description": "What is missing or uncertain."}},
          ["summary", "candidates", "therapy_hypotheses", "limitations"]),
]


# --- compact views: short tool outputs keep every LLM step cheap ---------------------
def _short_evidence(scored):
    return [f"{e['code']} {e['points']:+d}" for e in scored["evidence"] if e["points"]]


def _clinvar_line(clinvar):
    if not clinvar or not clinvar.get("ok"):
        return "ClinVar unavailable"
    if not clinvar["found"]:
        return "not in ClinVar"
    conditions = "; ".join(c["name"] for c in clinvar["conditions"][:3]) or "no condition given"
    return f"{clinvar['clinvar_id']}: {clinvar['classification']} ({clinvar['stars']}*) - {conditions}"


def _triage_view(result):
    genes = []
    for rank, g in enumerate(result["genes"][:TOP_GENES_SHOWN], start=1):
        genes.append({
            "rank": rank, "gene": g["gene"], "gene_score": g["score"],
            "gene_evidence": [f"{e['code']} {e['points']:+d}: {e['reason']}" for e in g["gene_evidence"]],
            "variants": [{"variant_id": v["variant_id"], "hgvs": v["hgvs"], "protein": v["protein"],
                          "zygosity": v["zygosity"], "points": v["points"], "category": v["category"],
                          "evidence": _short_evidence(v),
                          "clinvar": _clinvar_line(result["raw"][v["variant_id"]]["clinvar"])}
                         for v in g["variants"][:3]],
        })
    return {"counts": result["counts"], "warnings": result["warnings"], "hpo_ids": result["hpo_ids"],
            "genes_with_candidates": len(result["genes"]), "top_genes": genes}


def _evidence_view(scored, raw):
    g, c = raw["gnomad"], raw["clinvar"]
    return {
        "variant_id": scored["variant_id"], "gene": scored["gene"], "hgvs": scored["hgvs"],
        "protein": scored["protein"], "consequences": scored["consequences"], "zygosity": scored["zygosity"],
        "points": scored["points"], "category": scored["category"],
        "evidence": [f"{e['code']} {e['points']:+d}: {e['reason']}" for e in scored["evidence"]],
        "gnomad": ({"found": g["found"], "af": g.get("af"), "homozygotes": g.get("homozygotes"),
                    "popmax_faf95": g.get("popmax_faf95"), "in_silico": g.get("in_silico")}
                   if g.get("ok") else g.get("error")),
        "clinvar": ({"id": c.get("clinvar_id"), "classification": c.get("classification"),
                     "stars": c.get("stars"), "conditions": c.get("conditions"),
                     "nearby_pathogenic": [n["title"] for n in c.get("nearby_pathogenic", [])]}
                    if c.get("ok") and c.get("found") else _clinvar_line(c)),
    }


def _therapy_view(result):
    t = result["target"]
    view = {"gene": result["gene"], "note": result["note"],
            "disease_mechanism": result.get("disease_mechanism")}
    if t["ok"]:
        view["target_level"] = {
            "drug_rows": t["drug_count"], "tractable": t["tractable"],
            "pathways": [p["name"] for p in t["pathways"]],
            "drugs": [{k: d.get(k) for k in ("drug", "stage", "mechanism", "indications",
                                             "direction_caution", "direction_note")
                       if d.get(k)} for d in t["drugs"]]}
    else:
        view["target_level"] = t["error"]
    view["disease_level"] = [
        {"disease": d["name"], "drug_rows": d["drug_count"],
         "drugs": [{k: x.get(k) for k in ("drug", "stage", "mechanism", "drug_targets") if x.get(k)}
                   for x in d["drugs"]]}
        for d in result["diseases"] if d["drug_count"]]
    view["diseases_without_drugs"] = [d["name"] for d in result["diseases"] if not d["drug_count"]]
    neighbors = result.get("pathway_neighbors") or {}
    if neighbors.get("ok") and neighbors.get("drugs"):
        view["pathway_neighbors"] = {
            "note": neighbors.get("note"),
            "neighbors": [{"gene": n["gene"], "shared_disease": n.get("shared_disease"),
                           "drugs": [d["drug"] for d in n["drugs"][:3]]}
                          for n in neighbors.get("neighbors") or []],
            "drugs": [{k: d.get(k) for k in ("drug", "stage", "mechanism", "neighbor_gene",
                                             "shared_disease") if d.get(k)}
                      for d in neighbors.get("drugs") or []],
        }
    lit = result.get("literature_repurposing") or {}
    if lit.get("ok"):
        view["literature_repurposing"] = {
            "total_papers": lit.get("total_unique_papers") or len(lit.get("papers") or []),
            "papers": [{"pmid": p["pmid"], "year": p.get("year"), "title": p["title"],
                        "buckets": p.get("buckets"), "abstract": p.get("abstract"),
                        "url": p.get("url")} for p in lit.get("papers") or []],
            "note": lit.get("note"),
        }
    trials = result.get("clinical_trials") or {}
    if trials.get("ok"):
        view["clinical_trials"] = {
            "total_count": trials.get("total_count"),
            "studies": [{"nct_id": s["nct_id"], "title": s["title"], "phases": s.get("phases"),
                         "status": s.get("status"),
                         "interventions": [i["name"] for i in s.get("interventions") or []]}
                        for s in trials.get("studies") or []],
            "note": trials.get("note"),
        }
    return view


def _therapy_summary(result):
    t = result["target"]
    parts = [f"{t['drug_count']} target-level drug rows" if t["ok"] else "target not in Open Targets"]
    parts += [f"{d['name']}: {d['drug_count']} disease-level" for d in result["diseases"]]
    lit = result.get("literature_repurposing") or {}
    if lit.get("ok"):
        n = lit.get("total_unique_papers") or len(lit.get("papers") or [])
        parts.append(f"{n} repurposing papers")
    trials = result.get("clinical_trials") or {}
    if trials.get("ok"):
        parts.append(f"{len(trials.get('studies') or [])} clinical trials")
    neighbors = result.get("pathway_neighbors") or {}
    if neighbors.get("drugs"):
        parts.append(f"{len(neighbors['drugs'])} neighbor-gene drugs")
    mech = result.get("disease_mechanism")
    if mech:
        parts.append(f"mechanism={mech}")
    return f"{result['gene']}: " + "; ".join(parts)


# --- tool execution ---------------------------------------------------------------
class CaseRun:
    """Everything one analysis produces: tool results, step log, final answer, cost."""

    def __init__(self, case):
        self.case = case
        self.triage = None
        self.hpo_terms = []   # verified HPO terms from map_phenotype_to_hpo
        self.extra = {}       # variants checked with check_variant
        self.therapy = {}     # gene -> Open Targets + literature-repurposing result
        self.literature = {}  # gene -> PubMed gene/disease evidence
        self.calls_seen = set()
        self.steps = []
        self.final = None
        self.warnings = []
        self.usage = {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "llm_calls": 0, "cached_calls": 0}

    def known_variant_ids(self):
        return set(self.triage["scored"] if self.triage else []) | set(self.extra)

    def known_pmids(self):
        pmids = set()
        for r in self.literature.values():
            papers = (r["cited_in_clinvar_for_this_variant"] + r["mention_this_protein_change"]
                      + r["gene_disease"]["most_relevant"])
            pmids |= {p["pmid"] for p in papers}
        for result in self.therapy.values():
            lit = result.get("literature_repurposing") or {}
            pmids |= {p["pmid"] for p in lit.get("papers") or []}
        return pmids

    def known_drug_names(self):
        """Open Targets + pathway-neighbor drug names (literature/trials grounded separately)."""
        names = set()
        for result in self.therapy.values():
            for block in [result["target"], *result["diseases"]]:
                names |= {(d.get("drug") or "").upper() for d in block.get("drugs", [])}
            for d in (result.get("pathway_neighbors") or {}).get("drugs") or []:
                if d.get("drug"):
                    names.add(d["drug"].upper())
        return names

    def literature_drug_corpus(self):
        return " ".join(
            (result.get("literature_repurposing") or {}).get("drug_name_corpus") or ""
            for result in self.therapy.values())

    def known_ncts(self):
        ids = set()
        for result in self.therapy.values():
            ids |= known_nct_ids(result.get("clinical_trials"))
        return ids

    def trial_drug_names(self):
        names = set()
        for result in self.therapy.values():
            names |= intervention_names(result.get("clinical_trials"))
        return names

    def execute(self, name, args):
        """Run one tool. Returns (output for the model, one-line summary for the log)."""
        if name == "map_phenotype_to_hpo":
            mapped = map_phenotype(args.get("phrases", [])[:12])
            known = {t["id"] for t in self.hpo_terms}  # keep terms verified by earlier calls too
            self.hpo_terms += [m for m in mapped if m.get("id") and m["id"] not in known]
            view = [{"phrase": m["phrase"], "hpo_id": m.get("id"), "name": m.get("name"),
                     "exact_match": m.get("exact_match"), "alternatives": m.get("alternatives", [])[:2]}
                    for m in mapped]
            found = [m for m in mapped if m.get("id")]
            return view, ", ".join(f"{m['id']} {m['name']}" for m in found) or "no HPO terms found"

        if name == "triage_variants":
            parsed = read_variants(self.case["variants_file"], trio=self.case.get("trio"))
            if not parsed["ok"]:
                return {"error": parsed["error"]}, parsed["error"]
            verified = {t["id"] for t in self.hpo_terms}
            requested = [str(h) for h in args.get("hpo_ids", [])]
            hpo_ids = [h for h in requested if h in verified]
            rejected = [h for h in requested if h not in verified]
            if rejected:
                self.warnings.append(f"Rejected HPO IDs not returned by map_phenotype_to_hpo: {rejected}")
            cnv_events = None
            if self.case.get("cnv_file"):
                from tools.cnv import read_cnv
                cnv_parsed = read_cnv(self.case["cnv_file"])
                if cnv_parsed.get("ok"):
                    cnv_events = cnv_parsed["events"]
                else:
                    self.warnings.append(cnv_parsed.get("error", "cnv file unreadable"))
            self.triage = triage(
                parsed, hpo_ids, cnv_events=cnv_events,
                phenotype_text=self.case.get("phenotype"),
                hpo_names=[t.get("name") for t in self.hpo_terms if t.get("name")])
            view = _triage_view(self.triage)
            if rejected:
                view["rejected_hpo_ids"] = f"{rejected}: not returned by map_phenotype_to_hpo, ignored"
            if self.triage.get("panelapp", {}).get("panels"):
                view["panelapp"] = {
                    "panels": [{"name": p["name"], "n_genes": p.get("n_kept")}
                               for p in self.triage["panelapp"]["panels"]],
                    "candidate_genes_on_panel": sorted(
                        {g["gene"] for g in view["top_genes"]
                         if g["gene"] in (self.triage["panelapp"].get("genes") or {})}),
                }
            if self.triage.get("cnv"):
                view["cnv"] = [{"id": e.get("id"), "type": e.get("type"),
                                "region": f"{e['chrom']}:{e['start']}-{e['end']}",
                                "genes": e.get("genes")} for e in self.triage["cnv"]]
            if self.triage.get("trio"):
                view["trio"] = self.triage["trio"]
            top = ", ".join(f"{g['gene']} ({g['gene_score']})" for g in view["top_genes"][:3]) or "none"
            c = view["counts"]
            return view, (f"{c['variants_in_file']} variants, {c['candidates']} candidates, "
                          f"{c.get('cnv_events', 0)} CNVs, {c.get('panel_genes', 0)} panel genes, "
                          f"{len(hpo_ids)} HPO terms; top genes: {top}")

        if name == "get_gene_phenotype_match":
            gene = args.get("gene", "")
            match = (self.triage or {}).get("phenotype_matches", {}).get(gene)
            if match is None and self.triage and self.triage["hpo_ids"]:
                match = match_gene(gene, self.triage["hpo_ids"])
            if not match or not match.get("ok"):
                error = (match or {}).get("error", "run triage_variants with HPO terms first")
                return {"error": error}, error
            best = match["best"]
            return ({"gene": gene, "diseases": match["diseases"]},
                    f"{gene}: best match {best['name']} (similarity {best['similarity']}, "
                    f"{best['inheritance']})" if best else f"{gene}: no causal disease in Monarch")

        if name == "get_variant_evidence":
            vid = args.get("variant_id", "")
            if self.triage and vid in self.triage["scored"]:
                source = (self.triage["scored"][vid], self.triage["raw"][vid])
            else:
                source = self.extra.get(vid)
            if not source:
                return {"error": f"{vid} is not a triaged candidate"}, f"unknown variant {vid}"
            scored, raw = source
            if raw.get("cnv") and not raw.get("vep"):
                view = {
                    "variant_id": scored["variant_id"], "gene": scored["gene"],
                    "hgvs": None, "protein": None, "consequences": scored.get("consequences"),
                    "zygosity": scored.get("zygosity"), "points": scored["points"],
                    "category": scored["category"],
                    "evidence": [f"{e['code']} {e['points']:+d}: {e['reason']}" for e in scored["evidence"]],
                    "cnv": {"type": raw["cnv"].get("type"),
                            "region": f"{raw['cnv'].get('chrom')}:{raw['cnv'].get('start')}-{raw['cnv'].get('end')}",
                            "genes": raw["cnv"].get("genes")},
                }
                return view, f"{view['gene']} CNV: {view['points']} points, {view['category']}"
            view = _evidence_view(scored, raw)
            return view, f"{view['gene']} {view['protein'] or view['hgvs']}: {view['points']} points, {view['category']}"

        if name == "find_literature":
            gene = args.get("gene", "")
            variants = [v for g in (self.triage or {}).get("genes", []) if g["gene"] == gene for v in g["variants"][:2]]
            if not variants:
                return {"error": f"{gene} is not a triaged candidate gene"}, f"unknown gene {gene}"
            raws = [self.triage["raw"][v["variant_id"]]["clinvar"] for v in variants]
            result = find_literature(gene, args.get("disease") or None,
                                     [c["clinvar_id"] for c in raws if c.get("ok") and c.get("found")],
                                     [v["protein"] for v in variants if v["protein"]])
            self.literature[gene] = result
            view = {k: result[k] for k in ("gene", "disease", "cited_in_clinvar_for_this_variant",
                                           "mention_this_protein_change", "gene_disease")}
            return view, (f"{gene}: {len(result['cited_in_clinvar_for_this_variant'])} papers cited in ClinVar, "
                          f"{result['gene_disease']['total_papers']} on gene + disease")

        if name == "find_therapy_options":
            gene = args.get("gene", "")
            # Prefer an SNV with VEP; fall back to any scored gene entry (e.g. CNV-only)
            raw = next((r for r in (self.triage or {}).get("raw", {}).values()
                        if (r.get("vep") or {}).get("gene_symbol") == gene), None)
            scored = next((s for s in (self.triage or {}).get("scored", {}).values()
                           if s.get("gene") == gene), None)
            if not raw and not scored:
                return {"error": f"{gene} is not a triaged candidate gene"}, f"unknown gene {gene}"
            match = (self.triage.get("phenotype_matches") or {}).get(gene) or {}
            disease_ids = [d["id"] for d in (match.get("diseases") or [])[:2]]
            disease_name = (args.get("disease")
                            or ((match.get("best") or {}).get("name"))
                            or ((match.get("diseases") or [{}])[0].get("name")))
            ensembl = (raw.get("vep") or {}).get("gene_id") if raw else None
            consequences = (scored or {}).get("consequences") or (raw.get("vep") or {}).get("consequences")
            clinvar = (raw.get("clinvar") or {}) if raw else {}
            clinvar_text = " ".join(
                [clinvar.get("classification") or ""]
                + [c.get("name") or "" for c in clinvar.get("conditions") or []])
            if not ensembl:
                return {"error": f"no Ensembl gene ID for {gene} (CNV-only without VEP)"}, f"no gene_id for {gene}"
            result = therapy_options(ensembl, gene, disease_ids,
                                     consequences=consequences, clinvar_text=clinvar_text)
            pathways = [p["name"] for p in (result.get("target") or {}).get("pathways") or []]
            pubmed_lit = find_repurposing_literature(gene, disease_name, pathways)
            epmc = europepmc_repurposing(gene, disease_name)
            # Merge Europe PMC papers into the literature corpus (PMID-deduped)
            if epmc.get("ok") and epmc.get("papers"):
                seen = {p["pmid"] for p in pubmed_lit.get("papers") or []}
                for p in epmc["papers"]:
                    if p.get("pmid") and p["pmid"] not in seen:
                        pubmed_lit.setdefault("papers", []).append({**p, "buckets": ["europepmc"]})
                        seen.add(p["pmid"])
                pubmed_lit["drug_name_corpus"] = (
                    (pubmed_lit.get("drug_name_corpus") or "") + " " + (epmc.get("drug_name_corpus") or ""))
                pubmed_lit["total_unique_papers"] = len(pubmed_lit.get("papers") or [])
            result["literature_repurposing"] = pubmed_lit
            result["clinical_trials"] = search_trials(gene, disease_name)
            self.therapy[gene] = result
            return _therapy_view(result), _therapy_summary(result)

        if name == "check_variant":
            vep = annotate_variant(args.get("variant", ""))
            if not vep["ok"]:
                return {"error": vep["error"]}, vep["error"]
            from tools.gnomad import get_gene_constraint
            constraint = get_gene_constraint(vep["gene_symbol"]) if vep.get("gene_symbol") else None
            raw = {"vep": vep, "gnomad": get_frequency(vep["variant_id"]),
                   "clinvar": lookup_variant(vep["variant_id"], vep.get("hgvs_refseq")),
                   "constraint": constraint}
            scored = score_variant(vep, raw["gnomad"], raw["clinvar"], constraint=constraint)
            self.extra[vep["variant_id"]] = (scored, raw)
            view = _evidence_view(scored, raw)
            return view, f"{view['gene']} {view['protein'] or view['hgvs']}: {view['points']} points, {view['category']}"

        if name == "finish_report":
            unknown = {v for cand in args.get("candidates", []) for v in cand.get("variant_ids", [])}
            unknown -= self.known_variant_ids()
            if unknown:
                self.warnings.append(f"Agent cited variant IDs that no tool returned: {sorted(unknown)}")
            ot_names = self.known_drug_names()
            corpus = self.literature_drug_corpus()
            known_pmids = self.known_pmids()
            ncts = self.known_ncts()
            trial_drugs = self.trial_drug_names()
            invented, bad_lit, bad_trial = [], [], []
            for h in args.get("therapy_hypotheses", []):
                if h.get("level") == "pathway context":
                    continue
                drug = (h.get("drug") or "").strip()
                if not drug:
                    continue
                level = h.get("level")
                if level == "literature-suggested":
                    pmid = str(h.get("pmid") or "").strip()
                    if pmid not in known_pmids:
                        bad_lit.append(f"{drug} (PMID {pmid or 'missing'})")
                    elif not drug_mentioned_in_corpus(drug, corpus):
                        bad_lit.append(f"{drug} (not in returned abstracts)")
                elif level == "trial-suggested":
                    raw_nct = str(h.get("nct_id") or "").strip().upper().replace(" ", "")
                    nct = raw_nct if raw_nct.startswith("NCT") else (f"NCT{raw_nct}" if raw_nct else "")
                    if nct not in ncts:
                        bad_trial.append(f"{drug} ({nct or 'NCT missing'})")
                    elif drug.upper() not in trial_drugs and not any(
                            drug.upper() in t for t in trial_drugs):
                        bad_trial.append(f"{drug} (not an intervention in returned trials)")
                elif drug.upper() not in ot_names:
                    invented.append(drug.upper())
            if invented:
                self.warnings.append(
                    f"Agent named drugs that Open Targets did not return: {sorted(set(invented))}")
            if bad_lit:
                self.warnings.append(
                    f"Literature-suggested drugs not grounded in returned papers: {bad_lit}")
            if bad_trial:
                self.warnings.append(
                    f"Trial-suggested drugs not grounded in ClinicalTrials.gov results: {bad_trial}")
            pmids = {str(p.get("pmid", "")).strip() for p in args.get("key_publications", [])} - {""}
            pmids |= {str(h.get("pmid") or "").strip() for h in args.get("therapy_hypotheses", [])} - {""}
            if pmids - known_pmids:
                self.warnings.append(
                    f"Agent cited PMIDs that PubMed did not return: {sorted(pmids - known_pmids)}")
            self.final = args
            return {"status": "report received"}, f"{len(args.get('candidates', []))} candidates ranked"

        return {"error": f"unknown tool {name}"}, f"unknown tool {name}"

    def execute_once(self, name, args):
        """Same tool + same arguments twice: answer with a short note instead of re-sending the data."""
        key = (name, json.dumps({k: v for k, v in args.items() if k != "reason"}, sort_keys=True))
        if key in self.calls_seen and name != "finish_report":
            return ({"note": "Duplicate call: you already have this result above. Use it and move on."},
                    "duplicate call skipped")
        self.calls_seen.add(key)
        return self.execute(name, args)


def generic_file_name(path):
    """Never send the real file name to the LLM: it may contain a patient's name."""
    name = Path(path).name.lower()
    if name.endswith(".gz"):
        return "patient.vcf.gz"
    return "patient.vcf" if name.endswith(".vcf") else "patient.txt"


def _case_brief(case):
    """Privacy-safe case summary for the first user message (no real file names)."""
    lines = [
        f"Patient phenotype: {case['phenotype']}",
        f"Variant file: {generic_file_name(case['variants_file'])}",
    ]
    if case.get("cnv_file"):
        lines.append("CNV file: patient_cnvs.bed (pre-called; included when you call triage_variants).")
    if case.get("trio"):
        lines.append(f"Trio sample roles: {json.dumps(case['trio'])}")
    meta = case.get("alignment_meta")
    if case.get("alignment_file") or meta:
        fmt = (meta or {}).get("format") or (
            "cram" if str(case.get("alignment_file", "")).lower().endswith(".cram") else "bam")
        bits = [f"Alignment file: patient.{fmt} (header/context only — do not treat as called variants)."]
        if meta:
            if meta.get("samples"):
                bits.append(f"Read-group samples: {meta['samples']}.")
            if meta.get("platforms"):
                bits.append(f"Platforms: {meta['platforms']}.")
            if meta.get("note"):
                bits.append(meta["note"])
            elif not meta.get("ok"):
                bits.append(meta.get("error") or "Alignment could not be inspected.")
        else:
            bits.append("Triage still uses the VCF/HGVS variant file, not reads from the alignment.")
        lines.append(" ".join(bits))
    return "\n".join(lines)


def run_agent(case, max_steps=MAX_STEPS, on_event=print, model=None):
    """Let Grok drive the analysis. on_event(dict) is called for every step (UI hook)."""
    if case.get("alignment_file") and not case.get("alignment_meta"):
        from tools.bam import inspect_alignment
        case = {**case, "alignment_meta": inspect_alignment(case["alignment_file"])}
    run = CaseRun(case)
    history = [{"role": "system", "content": SYSTEM_PROMPT},
               {"role": "user", "content": _case_brief(case)}]
    for step in range(1, max_steps + 1):
        answer = llm.respond(history, TOOLS, model=model)
        if not answer["ok"]:
            run.warnings.append(answer["error"])
            on_event({"step": step, "type": "error", "text": answer["error"]})
            break
        run.usage["llm_calls"] += 1
        run.usage["cached_calls"] += answer["cached"]
        run.usage["cost_usd"] += answer["cost_usd"]
        for k in ("input_tokens", "output_tokens"):
            run.usage[k] += answer["usage"].get(k, 0)
        history += answer["output"]

        calls = [item for item in answer["output"] if item["type"] == "function_call"]
        for item in answer["output"]:
            if item["type"] == "message":
                text = " ".join(c.get("text", "") for c in item.get("content", []))
                if text.strip():
                    on_event({"step": step, "type": "message", "text": text.strip()})
        if not calls:
            history.append({"role": "user", "content": "Please continue: use the tools, then call finish_report."})
            continue

        for call in calls:
            try:
                args = json.loads(call.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            started = time.time()
            output, summary = run.execute_once(call["name"], args)
            event = {"step": step, "type": "tool", "tool": call["name"], "reason": args.get("reason", ""),
                     "args": {k: v for k, v in args.items() if k not in ("reason", "summary", "candidates",
                                                                       "limitations")},
                     "summary": summary, "seconds": round(time.time() - started, 1),
                     "llm_cached": answer["cached"]}
            run.steps.append(event)
            on_event(event)
            history.append({"type": "function_call_output", "call_id": call["call_id"],
                            "output": json.dumps(output, default=str)})
        if run.final:
            break
    if not run.final:
        run.warnings.append(f"Agent stopped after {max_steps} steps without finishing.")
    run.usage["model"] = model or llm.current_model()
    return run


def save_run(run, folder=RUNS_DIR):
    """Store the full run (inputs, every tool result, steps, conclusion) as JSON."""
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = folder / f"{run.case.get('id', 'case')}-{stamp}.json"
    n = 1
    while path.exists():  # two runs of the same case within one second
        n += 1
        path = folder / f"{run.case.get('id', 'case')}-{stamp}-{n}.json"
    data = {"case": {k: v for k, v in run.case.items() if k != "expected_gene"},
            "triage": run.triage, "extra": run.extra, "hpo_terms": run.hpo_terms, "therapy": run.therapy,
            "literature": run.literature,
            "steps": run.steps, "final": run.final,
            "warnings": run.warnings, "usage": run.usage, "created": stamp}
    path.write_text(json.dumps(data, indent=1, default=str))
    return path


def load_case(path):
    """case.json: {"id", "title", "phenotype", "variants_file"} (+ optional trio/cnv/alignment).

    Optional keys:
      trio: {"proband", "mother", "father"} sample names in a multi-sample VCF
      cnv_file: path to a BED/TSV of pre-called CNVs (relative to case.json)
      alignment_file: BAM/CRAM path (header inspected; not used for variant calling)
      expected_gene: for evaluation only
    """
    path = Path(path)
    case = json.loads(path.read_text())
    case["variants_file"] = str(path.parent / case["variants_file"])
    if case.get("cnv_file"):
        case["cnv_file"] = str(path.parent / case["cnv_file"])
    if case.get("alignment_file"):
        case["alignment_file"] = str(path.parent / case["alignment_file"])
    return case


def print_event(e):
    if e["type"] == "tool":
        cached = " [cached]" if e["llm_cached"] else ""
        print(f"[{e['step']}] {e['tool']}{cached} {e['args'] or ''}\n     why: {e['reason']}\n     got: {e['summary']}")
    else:
        print(f"[{e['step']}] {e['type']}: {e['text']}")


if __name__ == "__main__":
    import report

    parser = argparse.ArgumentParser(description="Run the RareDx agent on one case.")
    parser.add_argument("case", nargs="?", help="path to a case.json")
    parser.add_argument("--vcf", help="variant file (instead of a case.json)")
    parser.add_argument("--phenotype", default="not provided")
    args = parser.parse_args()
    if args.case:
        case = load_case(args.case)
    elif args.vcf:
        case = {"id": "cli-case", "title": "Command-line case",  # never the file name (privacy)
                "phenotype": args.phenotype, "variants_file": args.vcf}
    else:
        parser.error("give a case.json or --vcf")

    result = run_agent(case, on_event=print_event)
    run_path = save_run(result)
    report_path = report.write_report(result)
    u = result.usage
    print(f"\nmodel {u['model']} | {u['llm_calls']} LLM calls ({u['cached_calls']} cached) | "
          f"{u['input_tokens']} in / {u['output_tokens']} out tokens | est. ${u['cost_usd']:.4f}")
    for w in result.warnings:
        print("WARNING:", w)
    print(f"run saved: {run_path}\nreport:    {report_path}")
    if case.get("expected_gene") and result.final:
        top = (result.final.get("candidates") or [{}])[0].get("gene")
        print(f"evaluation: expected {case['expected_gene']}, agent ranked first: {top} "
              f"-> {'CORRECT' if top == case['expected_gene'] else 'WRONG'}")
