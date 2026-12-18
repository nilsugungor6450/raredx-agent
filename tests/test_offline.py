"""Offline tests: no network, no LLM credit. Run:  python -m unittest discover tests"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent import CaseRun, generic_file_name  # noqa: E402
from scoring import (  # noqa: E402
    DE_NOVO_POINTS, PANEL_PRIOR_POINTS, category, rank_genes, score_cnv, score_variant,
)
from tools.cnv import parse_cnv_text  # noqa: E402
from tools.opentargets import _best_first, _drug_key, infer_mechanism  # noqa: E402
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

    def test_trio_de_novo_and_inherited(self):
        header = ["##fileformat=VCFv4.2",
                  "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tCHILD\tMOM\tDAD"]
        lines = header + [
            "1\t100\t.\tA\tG\t.\tPASS\t.\tGT\t0/1\t0/0\t0/0",  # de novo
            "1\t200\t.\tC\tT\t.\tPASS\t.\tGT\t0/1\t0/1\t0/0",  # maternal
            "1\t300\t.\tG\tA\t.\tPASS\t.\tGT\t0/1\t./.\t0/0",  # unknown (mom no-call)
        ]
        parsed = parse_vcf_lines(lines, trio={"proband": "CHILD", "mother": "MOM", "father": "DAD"})
        self.assertTrue(parsed["ok"])
        by_var = {v["variant"]: v for v in parsed["variants"]}
        self.assertEqual(by_var["1-100-A-G"]["segregation"]["pattern"], "de_novo")
        self.assertEqual(by_var["1-200-C-T"]["segregation"]["pattern"], "maternal")
        self.assertEqual(by_var["1-300-G-A"]["segregation"]["pattern"], "unknown")


def vep(consequences, gene="GENE1", vid="1-100-A-G", hgvsp=None, mane_select="NM_1.1",
        exon="2/10", canonical=True):
    return {"ok": True, "variant_id": vid, "gene_symbol": gene, "consequences": consequences,
            "hgvs_refseq": "NM_1.1:c.1A>G", "hgvsp": hgvsp, "mane_select": mane_select,
            "canonical": canonical, "exon": exon, "biotype": "protein_coding"}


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
        self.assertIn("PVS1_Strong", {e["code"] for e in scored["evidence"]})

    def test_pvs1_last_exon_and_non_mane_downgrade(self):
        last = score_variant(vep(["frameshift_variant"], exon="8/8"), ABSENT, {"ok": True, "found": False})
        self.assertIn("PVS1_Moderate", {e["code"] for e in last["evidence"]})
        self.assertEqual([e["points"] for e in last["evidence"] if e["code"].startswith("PVS1")][0], 2)
        non_mane = score_variant(
            vep(["stop_gained"], mane_select=None, canonical=True, exon="2/10"),
            ABSENT, {"ok": True, "found": False})
        self.assertIn("PVS1_Moderate", {e["code"] for e in non_mane["evidence"]})

    def test_lof_uses_tighter_bs1(self):
        mid = {"ok": True, "found": True, "af": 0.005, "popmax_faf95": 0.005,
               "popmax_population": "nfe", "homozygotes": 0, "url": "gnomad"}
        lof = score_variant(vep(["stop_gained"]), mid, {"ok": True, "found": False})
        syn = score_variant(vep(["synonymous_variant"]), mid, {"ok": True, "found": False})
        self.assertIn("BS1", {e["code"] for e in lof["evidence"]})
        self.assertNotIn("BS1", {e["code"] for e in syn["evidence"] if e["points"]})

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
        codes = {e["code"] for e in genes["CARRIER"]["gene_evidence"]}
        self.assertIn("PP4_heuristic", codes)
        self.assertIn("inheritance_heuristic", codes)
        self.assertIn("two_hits_unphased", {e["code"] for e in genes["REC"]["gene_evidence"]})

    def test_spliceai_pp3_bp4_and_skip_canonical_splice(self):
        high = {"ok": True, "found": True, "af": 1e-5, "popmax_faf95": 1e-5,
                "popmax_population": "nfe", "homozygotes": 0, "url": "g",
                "in_silico": {"spliceai_ds_max": 0.85}}
        low = {**high, "in_silico": {"spliceai_ds_max": 0.05}}
        syn = score_variant(vep(["synonymous_variant"]), high, {"ok": True, "found": False})
        self.assertIn("PP3_splice_Supporting", {e["code"] for e in syn["evidence"]})
        benignish = score_variant(vep(["synonymous_variant"]), low, {"ok": True, "found": False})
        self.assertIn("BP4_splice_Supporting", {e["code"] for e in benignish["evidence"]})
        canon = score_variant(vep(["splice_donor_variant"]), high, {"ok": True, "found": False},
                              constraint={"ok": True, "found": True, "lof_constrained": True,
                                          "oe_lof_upper": 0.1, "pLI": 1.0, "url": "c"})
        self.assertTrue(any(e["code"].startswith("PVS1") for e in canon["evidence"]))
        self.assertNotIn("PP3_splice_Supporting", {e["code"] for e in canon["evidence"]})

    def test_pvs1_downgrades_when_gene_not_constrained(self):
        loose = {"ok": True, "found": True, "lof_constrained": False, "oe_lof_upper": 0.8,
                 "pLI": 0.01, "url": "c"}
        tight = {"ok": True, "found": True, "lof_constrained": True, "oe_lof_upper": 0.1,
                 "pLI": 1.0, "url": "c"}
        a = score_variant(vep(["stop_gained"]), ABSENT, {"ok": True, "found": False}, constraint=loose)
        b = score_variant(vep(["stop_gained"]), ABSENT, {"ok": True, "found": False}, constraint=tight)
        self.assertEqual([e["points"] for e in a["evidence"] if e["code"].startswith("PVS1")][0], 2)
        self.assertEqual([e["points"] for e in b["evidence"] if e["code"].startswith("PVS1")][0], 4)

    def test_de_novo_adds_ps2(self):
        scored = score_variant(vep(["missense_variant"], "GENE1", "1-100-A-G"), ABSENT,
                               {"ok": True, "found": False}, "heterozygous",
                               segregation={"pattern": "de_novo", "mother_gt": "0/0", "father_gt": "0/0"})
        self.assertIn(DE_NOVO_POINTS, [e["points"] for e in scored["evidence"] if e["code"] == "PS2_Strong"])
        self.assertGreaterEqual(scored["points"], DE_NOVO_POINTS)

    def test_cnv_deletion_and_panel_prior(self):
        cnv_scored = score_cnv({"chrom": "15", "start": 1, "end": 100, "type": "DEL", "id": "c1"},
                               ["BUB1B"])
        self.assertEqual(cnv_scored[0]["points"], 4)
        genes = rank_genes(cnv_scored, panel_genes={"BUB1B": {"panel": "Growth failure", "confidence": "green"}})
        self.assertEqual(genes[0]["score"], 4 + PANEL_PRIOR_POINTS)
        codes = {e["code"] for e in genes[0]["gene_evidence"]}
        self.assertIn("panel_prior", codes)

    def test_cnv_bed_parse(self):
        parsed = parse_cnv_text("chr15\t40170000\t40190000\tDEL\tmy_del\n")
        self.assertEqual(len(parsed["events"]), 1)
        self.assertEqual(parsed["events"][0]["chrom"], "15")
        self.assertEqual(parsed["events"][0]["start"], 40170001)  # BED 0-based -> 1-based
        self.assertEqual(parsed["events"][0]["type"], "DEL")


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

    def test_infer_mechanism_lof_gof(self):
        self.assertEqual(infer_mechanism(["stop_gained"]), "LoF")
        self.assertEqual(infer_mechanism(["missense_variant"], "gain-of-function variant"), "GoF")
        self.assertEqual(infer_mechanism(["missense_variant"]), "unknown")

    def test_trial_suggested_must_match_nct(self):
        run = CaseRun({"phenotype": "x", "variants_file": "patient.vcf"})
        run.therapy["SCN1A"] = {
            "target": {"ok": True, "drugs": [{"drug": "STIRIPENTOL"}]}, "diseases": [],
            "clinical_trials": {
                "ok": True,
                "studies": [{"nct_id": "NCT04442295",
                             "interventions": [{"name": "Cannabidiol", "type": "DRUG"}]}],
            },
            "literature_repurposing": {"ok": True, "papers": [], "drug_name_corpus": ""},
        }
        run.execute("finish_report", {
            "summary": "s", "limitations": "l", "candidates": [],
            "therapy_hypotheses": [
                {"drug": "Cannabidiol", "level": "trial-suggested", "nct_id": "NCT04442295",
                 "rationale": "r"},
                {"drug": "Inventol", "level": "trial-suggested", "nct_id": "NCT04442295",
                 "rationale": "r"},
                {"drug": "Cannabidiol", "level": "trial-suggested", "nct_id": "NCT00000000",
                 "rationale": "r"},
            ],
            "key_publications": []})
        joined = " ".join(run.warnings)
        self.assertIn("Inventol", joined)
        self.assertIn("NCT00000000", joined)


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
