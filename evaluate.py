"""Benchmark: where does the expected gene end up?

Default: demo cases, deterministic triage only (no LLM).
  python evaluate.py
  python evaluate.py --agent

Blind dataset (outside the repo):
  python evaluate.py --datasets
  python evaluate.py --datasets ~/Projects/datasets/inputs
"""
import argparse
import json
from pathlib import Path

from agent import load_case, run_agent
from pipeline import triage
from tools.phenotype import map_phenotype
from tools.vcf import read_variants

HERE = Path(__file__).resolve().parent
DEMO_CASES = sorted(HERE.glob("demo_case/*/case.json"))
DEFAULT_DATASETS = HERE.parent / "datasets" / "inputs"


def rank_of(genes, expected):
    return next((i for i, g in enumerate(genes, 1) if g["gene"] == expected), None)


def expected_gene(case, case_dir):
    if case.get("expected_gene"):
        return case["expected_gene"]
    # Blind dataset: truth lives next to inputs/, never loaded by the agent
    truth = case_dir.parent.parent / "answer_keys" / case_dir.name / "truth.json"
    if truth.exists():
        return json.loads(truth.read_text())["gene"]
    return None


def hpo_from_phenotype(text, limit=8):
    """Cheap HPO mapping for triage-only eval (mirrors what the agent would do)."""
    phrases = []
    for chunk in text.replace("Clinical features:", ",").split(","):
        chunk = chunk.strip(" .;")
        if 3 <= len(chunk) <= 40:
            phrases.append(chunk)
        if len(phrases) >= limit:
            break
    return [m["id"] for m in map_phenotype(phrases[:limit]) if m.get("id")]


def eval_case(path, use_agent=False):
    case = load_case(path)
    case_dir = path.parent
    expected = expected_gene(case, case_dir)
    parsed = read_variants(case["variants_file"], trio=case.get("trio"))
    cnv_events = None
    if case.get("cnv_file"):
        from tools.cnv import read_cnv
        c = read_cnv(case["cnv_file"])
        if c.get("ok"):
            cnv_events = c["events"]
    without = rank_of(triage(parsed)["genes"], expected)
    hpo = [t["id"] for t in case.get("hpo_terms", [])] or hpo_from_phenotype(case["phenotype"])
    with_pheno = triage(parsed, hpo, cnv_events=cnv_events, phenotype_text=case["phenotype"],
                        hpo_names=None)
    row = {
        "case": case["id"], "expected": expected, "variants": len(parsed["variants"]),
        "no_phenotype": without,
        "with_phenotype": rank_of(with_pheno["genes"], expected),
        "top3": ", ".join(f"{g['gene']} {g['score']}" for g in with_pheno["genes"][:3]),
        "panel_genes": (with_pheno.get("counts") or {}).get("panel_genes", 0),
    }
    if use_agent:
        run = run_agent(case, on_event=lambda e: None)
        row["agent_first"] = ((run.final or {}).get("candidates") or [{}])[0].get("gene")
        row["agent_cost"] = run.usage["cost_usd"]
        if not run.final or run.warnings:
            print(f"  [{case['id']}] agent warnings: {run.warnings}")
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", action="store_true", help="also run the LLM agent")
    parser.add_argument("--datasets", nargs="?", const=str(DEFAULT_DATASETS), default=None,
                        help="evaluate blind dataset inputs (default: ../datasets/inputs)")
    args = parser.parse_args()

    if args.datasets:
        root = Path(args.datasets)
        cases = sorted(root.glob("case_*/case.json"))
        if not cases:
            raise SystemExit(f"no case_*/case.json under {root}")
        label = f"datasets ({root})"
    else:
        cases = DEMO_CASES
        label = "demo cases"

    rows = []
    print(f"Evaluating {len(cases)} {label}")
    for path in cases:
        rows.append(eval_case(path, use_agent=args.agent))

    print(f"{'case':<14} {'expected':<8} {'#var':>4} {'rank (no pheno)':>15} {'rank (pheno)':>12}  top 3 with phenotype")
    for r in rows:
        line = (f"{r['case']:<14} {str(r['expected']):<8} {r['variants']:>4} {str(r['no_phenotype']):>15} "
                f"{str(r['with_phenotype']):>12}  {r['top3']}")
        if args.agent:
            line += f" | agent: {r['agent_first']} (${r['agent_cost']:.4f})"
        print(line)
    hits = sum(r["with_phenotype"] == 1 for r in rows if r["expected"])
    n = sum(1 for r in rows if r["expected"])
    print(f"\nexpected gene ranked #1 with phenotype: {hits}/{n}")


if __name__ == "__main__":
    main()
