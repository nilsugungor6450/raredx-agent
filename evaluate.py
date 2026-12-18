"""Benchmark on the demo cases: where does the expected gene end up?

Default: deterministic triage only (no LLM, no credit), with and without phenotype.
--agent also runs the full agent (uses credit unless cached).
Run:  python evaluate.py            python evaluate.py --agent
"""
import argparse
from pathlib import Path

from agent import load_case, run_agent
from pipeline import triage
from tools.vcf import read_variants

CASES = sorted(Path(__file__).resolve().parent.glob("demo_case/*/case.json"))


def rank_of(genes, expected):
    return next((i for i, g in enumerate(genes, 1) if g["gene"] == expected), None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", action="store_true", help="also run the LLM agent")
    args = parser.parse_args()

    rows = []
    for path in CASES:
        case = load_case(path)
        parsed = read_variants(case["variants_file"])
        hpo = [t["id"] for t in case.get("hpo_terms", [])]
        without = rank_of(triage(parsed)["genes"], case["expected_gene"])
        with_pheno = triage(parsed, hpo)
        row = {"case": case["id"], "expected": case["expected_gene"], "variants": len(parsed["variants"]),
               "no_phenotype": without, "with_phenotype": rank_of(with_pheno["genes"], case["expected_gene"]),
               "top3": ", ".join(f"{g['gene']} {g['score']}" for g in with_pheno["genes"][:3])}
        if args.agent:
            run = run_agent(case, on_event=lambda e: None)
            row["agent_first"] = ((run.final or {}).get("candidates") or [{}])[0].get("gene")
            row["agent_cost"] = run.usage["cost_usd"]
            if not run.final or run.warnings:
                print(f"  [{case['id']}] agent warnings: {run.warnings}")
        rows.append(row)

    print(f"{'case':<14} {'expected':<8} {'#var':>4} {'rank (no pheno)':>15} {'rank (pheno)':>12}  top 3 with phenotype")
    for r in rows:
        line = (f"{r['case']:<14} {r['expected']:<8} {r['variants']:>4} {str(r['no_phenotype']):>15} "
                f"{str(r['with_phenotype']):>12}  {r['top3']}")
        if args.agent:
            line += f" | agent: {r['agent_first']} (${r['agent_cost']:.4f})"
        print(line)
    hits = sum(r["with_phenotype"] == 1 for r in rows)
    print(f"\nexpected gene ranked #1 with phenotype: {hits}/{len(rows)}")


if __name__ == "__main__":
    main()
