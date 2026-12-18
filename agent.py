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
from tools.phenotype import map_phenotype, match_gene
from tools.vcf import read_variants
from tools.vep import annotate_variant

MAX_STEPS = 10
TOP_GENES_SHOWN = 5
RUNS_DIR = Path(__file__).resolve().parent / "runs"

SYSTEM_PROMPT = """You are RareDx, a research assistant for rare-disease variant interpretation.
You get a patient case (phenotype + variant file) and tools. Work like a careful clinical geneticist:
1. Pick the 4-8 most specific clinical features from the phenotype text and call map_phenotype_to_hpo.
   Keep only terms that really match; drop vague ones.
2. Call triage_variants with those HPO IDs: it annotates, filters and scores the whole file, matches
   each candidate gene's diseases to the phenotype, and checks inheritance against zygosity.
3. Inspect the strongest candidates (usually 2-4 calls): get_variant_evidence for variant-level
   evidence, get_gene_phenotype_match for the gene's diseases, similarity scores and inheritance.
4. Use check_variant only for a variant that is NOT in the file (e.g. mentioned in the case text).
5. Call finish_report once you can rank the candidates.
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
           "limitations": {"type": "string", "description": "What is missing or uncertain."}},
          ["summary", "candidates", "limitations"]),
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


# --- tool execution ---------------------------------------------------------------
class CaseRun:
    """Everything one analysis produces: tool results, step log, final answer, cost."""

    def __init__(self, case):
        self.case = case
        self.triage = None
        self.hpo_terms = []   # verified HPO terms from map_phenotype_to_hpo
        self.extra = {}       # variants checked with check_variant
        self.steps = []
        self.final = None
        self.warnings = []
        self.usage = {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "llm_calls": 0, "cached_calls": 0}

    def known_variant_ids(self):
        return set(self.triage["scored"] if self.triage else []) | set(self.extra)

    def execute(self, name, args):
        """Run one tool. Returns (output for the model, one-line summary for the log)."""
        if name == "map_phenotype_to_hpo":
            mapped = map_phenotype(args.get("phrases", [])[:12])
            self.hpo_terms = [m for m in mapped if m.get("id")]
            view = [{"phrase": m["phrase"], "hpo_id": m.get("id"), "name": m.get("name"),
                     "exact_match": m.get("exact_match"), "alternatives": m.get("alternatives", [])[:2]}
                    for m in mapped]
            return view, ", ".join(f"{m['id']} {m['name']}" for m in self.hpo_terms) or "no HPO terms found"

        if name == "triage_variants":
            parsed = read_variants(self.case["variants_file"])
            if not parsed["ok"]:
                return {"error": parsed["error"]}, parsed["error"]
            hpo_ids = [h for h in args.get("hpo_ids", []) if str(h).startswith("HP:")]
            self.triage = triage(parsed, hpo_ids)
            view = _triage_view(self.triage)
            top = ", ".join(f"{g['gene']} ({g['gene_score']})" for g in view["top_genes"][:3]) or "none"
            c = view["counts"]
            return view, (f"{c['variants_in_file']} variants, {c['candidates']} candidates, "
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
            view = _evidence_view(*source)
            return view, f"{view['gene']} {view['protein'] or view['hgvs']}: {view['points']} points, {view['category']}"

        if name == "check_variant":
            vep = annotate_variant(args.get("variant", ""))
            if not vep["ok"]:
                return {"error": vep["error"]}, vep["error"]
            raw = {"vep": vep, "gnomad": get_frequency(vep["variant_id"]),
                   "clinvar": lookup_variant(vep["variant_id"], vep.get("hgvs_refseq"))}
            scored = score_variant(vep, raw["gnomad"], raw["clinvar"])
            self.extra[vep["variant_id"]] = (scored, raw)
            view = _evidence_view(scored, raw)
            return view, f"{view['gene']} {view['protein'] or view['hgvs']}: {view['points']} points, {view['category']}"

        if name == "finish_report":
            unknown = {v for cand in args.get("candidates", []) for v in cand.get("variant_ids", [])}
            unknown -= self.known_variant_ids()
            if unknown:
                self.warnings.append(f"Agent cited variant IDs that no tool returned: {sorted(unknown)}")
            self.final = args
            return {"status": "report received"}, f"{len(args.get('candidates', []))} candidates ranked"

        return {"error": f"unknown tool {name}"}, f"unknown tool {name}"


def run_agent(case, max_steps=MAX_STEPS, on_event=print):
    """Let Grok drive the analysis. on_event(dict) is called for every step (UI hook)."""
    run = CaseRun(case)
    history = [{"role": "system", "content": SYSTEM_PROMPT},
               {"role": "user", "content": f"Patient phenotype: {case['phenotype']}\n"
                                           f"Variant file: {Path(case['variants_file']).name}"}]
    for step in range(1, max_steps + 1):
        answer = llm.respond(history, TOOLS)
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
            output, summary = run.execute(call["name"], args)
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
    run.usage["model"] = llm.current_model()
    return run


def save_run(run):
    """Store the full run (inputs, every tool result, steps, conclusion) as JSON."""
    RUNS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = RUNS_DIR / f"{run.case.get('id', 'case')}-{stamp}.json"
    data = {"case": {k: v for k, v in run.case.items() if k != "expected_gene"},
            "triage": run.triage, "extra": run.extra, "steps": run.steps, "final": run.final,
            "warnings": run.warnings, "usage": run.usage, "created": stamp}
    path.write_text(json.dumps(data, indent=1, default=str))
    return path


def load_case(path):
    """case.json: {"id", "title", "phenotype", "variants_file"} (+ "expected_gene" for evaluation only)."""
    path = Path(path)
    case = json.loads(path.read_text())
    case["variants_file"] = str(path.parent / case["variants_file"])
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
        case = {"id": Path(args.vcf).stem, "title": Path(args.vcf).name,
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
