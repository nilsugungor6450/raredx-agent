"""Offline tests: no network, no LLM credit. Run:  python -m unittest discover tests"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent import CaseRun, generic_file_name  # noqa: E402
from scoring import category, rank_genes, score_variant  # noqa: E402
from tools.opentargets import _best_first, _drug_key  # noqa: E402
from tools.pubmed import drug_mentioned_in_corpus  # noqa: E402
from tools.variants import normalize_variant_id  # noqa: E402
from tools.vcf import parse_vcf_lines  # noqa: E402

HEADER = ["##fileformat=VCFv4.2", "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tP1"]


def vcf(*rows, extra_header=()):
    return [HEADER[0], *extra_header, HEADER[1], *rows]


class VcfParsing(unittest.TestCase):
    def test_zygosity_from_genotype(self):
        parsed = parse_vcf_lines(vcf("chr1\t100\t.\tA\tG\t.\tPASS\t.\tGT\t0/1",
                                     "1\t200\trs5\tC\tT\t.\tPASS\t.\tGT\t1|1",
                                     "X\t300\t.\tG\tA\t.\tPASS\t.\tGT\t1"))
        self.assertTrue(parsed["ok"])
        self.assertEqual([v["variant"] for v in parsed["variants"]], ["1-100-A-G", "1-200-C-T", "X-300-G-A"])
        self.assertEqual([v["zygosity"] for v in parsed["variants"]], ["heterozygous", "homozygous", "hemizygous"])
        self.assertEqual(parsed["variants"][1]["rsid"], "rs5")

    def test_multiallelic_filter_and_not_carried(self):
        parsed = parse_vcf_lines(vcf("1\t100\t.\tA\tG,T\t.\tPASS\t.\tGT\t1/2",
                                     "1\t200\t.\tC\tT\t.\tLowQual\t.\tGT\t0/1",
                                     "1\t300\t.\tG\tA\t.\tPASS\t.\tGT\t0/0",
                                     "1\t400\t.\tG\t<DEL>\t.\tPASS\t.\tGT\t0/1"))
        self.assertEqual([v["variant"] for v in parsed["variants"]], ["1-100-A-G", "1-100-A-T"])
        self.assertEqual(parsed["skipped"], {"failed_filter": 1, "not_carried": 1,
                                             "unsupported_allele": 1, "malformed": 0})

    def test_grch37_warning(self):
        parsed = parse_vcf_lines(vcf("1\t100\t.\tA\tG\t.\tPASS\t.\tGT\t0/1",
                                     extra_header=["##reference=hg19"]))
        self.assertTrue(parsed["warnings"])

    def test_variant_id_normalisation(self):
        self.assertEqual(normalize_variant_id("chr15:40176672:c:t"), "15-40176672-C-T")
        self.assertEqual(normalize_variant_id("chrM-73-A-G"), "MT-73-A-G")
        self.assertIsNone(normalize_variant_id("NM_001211.6:c.580C>T"))


def vep(consequences, gene="GENE1", vid="1-100-A-G", hgvsp=None):
    return {"ok": True, "variant_id": vid, "gene_symbol": gene, "consequences": consequences,
            "hgvs_refseq": "NM_1.1:c.1A>G", "hgvsp": hgvsp}


ABSENT = {"ok": True, "found": False, "url": "gnomad"}
COMMON = {"ok": True, "found": True, "af": 0.2, "popmax_faf95": 0.2, "popmax_population": "nfe",
          "homozygotes": 900, "url": "gnomad"}
CLINVAR_P = {"ok": True, "found": True, "classification": "Pathogenic", "stars": 2, "clinvar_id": "VCV1",
             "review_status": "criteria provided, multiple submitters, no conflicts", "conditions": [],
             "url": "clinvar", "nearby_pathogenic": []}


class Scoring(unittest.TestCase):
    def test_category_thresholds(self):
        self.assertEqual([category(p) for p in (10, 6, 0, -1, -7)],
                         ["Pathogenic", "Likely pathogenic", "Uncertain significance", "Likely benign", "Benign"])

    def test_loss_of_function_absent_and_in_clinvar(self):
        scored = score_variant(vep(["stop_gained"]), ABSENT, CLINVAR_P, "heterozygous")
        self.assertEqual(scored["points"], 4 + 1 + 4)
        self.assertEqual(scored["category"], "Likely pathogenic")

    def test_common_variant_is_benign(self):
        scored = score_variant(vep(["synonymous_variant"]), COMMON, {"ok": True, "found": False})
        self.assertEqual({e["code"] for e in scored["evidence"] if e["points"]}, {"BA1", "BS2_Moderate"})
        self.assertEqual(scored["category"], "Benign")

    def test_two_hits_and_carrier_penalty(self):
        a = score_variant(vep(["stop_gained"], "REC", "1-100-A-G"), ABSENT, CLINVAR_P, "heterozygous")
        b = score_variant(vep(["stop_gained"], "REC", "1-200-A-G"), ABSENT, CLINVAR_P, "heterozygous")
        c = score_variant(vep(["stop_gained"], "CARRIER", "2-100-A-G"), ABSENT, CLINVAR_P, "heterozygous")
        recessive = {"points": 4, "reason": "match", "source": "monarch", "disease": "D",
                     "inheritance": "Autosomal recessive inheritance"}
        genes = {g["gene"]: g for g in rank_genes([a, b, c], {"REC": recessive, "CARRIER": recessive})}
        self.assertEqual(genes["REC"]["score"], 9 + 2 + 4)
        self.assertEqual(genes["CARRIER"]["score"], 9 + 4 - 3)
        self.assertEqual(rank_genes([a, b, c])[0]["gene"], "REC")


class AgentGuards(unittest.TestCase):
    def test_file_name_never_reaches_the_llm(self):
        self.assertEqual(generic_file_name("Jane_Doe_exome.vcf.gz"), "patient.vcf.gz")
        self.assertEqual(generic_file_name("/x/Jane Doe.VCF"), "patient.vcf")
        self.assertEqual(generic_file_name("list.txt"), "patient.txt")

    def test_finish_report_flags_identifiers_no_tool_returned(self):
        run = CaseRun({"phenotype": "x", "variants_file": "patient.vcf"})
        run.execute("finish_report", {
            "summary": "s", "limitations": "l",
            "candidates": [{"gene": "G", "variant_ids": ["1-1-A-G"], "assessment": "a", "phenotype_fit": "weak"}],
            "therapy_hypotheses": [{"drug": "Inventol", "level": "disease-level", "rationale": "r"},
                                   {"drug": "mTOR", "level": "pathway context", "rationale": "r"}],
            "key_publications": [{"pmid": "123", "relevance": "r"}]})
        joined = " ".join(run.warnings)
        self.assertIn("1-1-A-G", joined)
        self.assertIn("INVENTOL", joined)
        self.assertNotIn("MTOR", joined)  # pathway context is not a drug claim
        self.assertIn("123", joined)
        self.assertIsNotNone(run.final)

    def test_literature_suggested_drug_must_appear_in_abstract(self):
        run = CaseRun({"phenotype": "x", "variants_file": "patient.vcf"})
        run.therapy["SCN1A"] = {
            "target": {"ok": True, "drugs": []}, "diseases": [],
            "literature_repurposing": {
                "ok": True, "papers": [{"pmid": "999", "title": "Stiripentol for Dravet", "abstract": None}],
                "drug_name_corpus": "stiripentol for dravet syndrome drug repurposing",
            }}
        run.execute("finish_report", {
            "summary": "s", "limitations": "l", "candidates": [],
            "therapy_hypotheses": [
                {"drug": "Stiripentol", "level": "literature-suggested", "pmid": "999", "rationale": "r"},
                {"drug": "Inventol", "level": "literature-suggested", "pmid": "999", "rationale": "r"},
                {"drug": "Ghostol", "level": "literature-suggested", "pmid": "1", "rationale": "r"},
            ],
            "key_publications": []})
        joined = " ".join(run.warnings)
        self.assertIn("Inventol", joined)
        self.assertIn("Ghostol", joined)
        self.assertNotIn("Stiripentol (not in", joined)

    def test_duplicate_calls_are_not_rerun(self):
        run = CaseRun({"phenotype": "x", "variants_file": "patient.vcf"})
        first = run.execute_once("get_variant_evidence", {"variant_id": "1-1-A-G", "reason": "a"})
        again = run.execute_once("get_variant_evidence", {"variant_id": "1-1-A-G", "reason": "b"})
        self.assertIn("error", first[0])
        self.assertIn("Duplicate", again[0]["note"])


class RepurposingHelpers(unittest.TestCase):
    def test_drug_mentioned_in_corpus(self):
        corpus = "fenfluramine hydrochloride reduced seizures in dravet syndrome"
        self.assertTrue(drug_mentioned_in_corpus("Fenfluramine", corpus))
        self.assertTrue(drug_mentioned_in_corpus("FENFLURAMINE HYDROCHLORIDE", corpus))
        self.assertFalse(drug_mentioned_in_corpus("Inventol", corpus))
        self.assertFalse(drug_mentioned_in_corpus("ab", corpus))

    def test_salt_form_dedup(self):
        self.assertEqual(_drug_key("FENFLURAMINE HYDROCHLORIDE"), "FENFLURAMINE")
        rows = _best_first([
            {"drug": "FENFLURAMINE HYDROCHLORIDE", "stage": "APPROVAL"},
            {"drug": "FENFLURAMINE", "stage": "APPROVAL"},
            {"drug": "STIRIPENTOL", "stage": "PHASE_3"},
        ])
        self.assertEqual([r["drug"] for r in rows], ["FENFLURAMINE HYDROCHLORIDE", "STIRIPENTOL"])


class AppRenders(unittest.TestCase):
    """Every page renders from the saved library runs without an exception."""

    def test_pages(self):
        try:
            from streamlit.testing.v1 import AppTest
        except ImportError:
            self.skipTest("streamlit not installed")
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
        self.assertFalse(app.exception, app.exception)
        for page in ("Case library", "Benchmark", "Method"):
            app.sidebar.radio[0].set_value(page).run()
            self.assertFalse(app.exception, f"{page}: {app.exception}")
        html = " ".join(m.value for m in app.markdown)
        self.assertIn("rx-pipe", html)


if __name__ == "__main__":
    unittest.main()
