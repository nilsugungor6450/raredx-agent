"""Build the synthetic "spike-in" demo cases from real ClinVar records.

Each case = one shared background (benign variants + a few carrier variants, like
any real genome) + the case's real pathogenic variant(s). Coordinates are not typed
by hand: every ClinVar record's RefSeq HGVS is sent through Ensembl VEP, which
returns the GRCh38 VCF representation.

These are NOT real patients. The phenotype texts are textbook-style summaries.
Run: python demo_case/build_demo_cases.py
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools.clinvar import TITLE_HGVS  # noqa: E402
from tools.http_cache import request_json  # noqa: E402
from tools.phenotype import map_phenotype  # noqa: E402
from tools.vep import annotate_variants  # noqa: E402

HERE = Path(__file__).resolve().parent

# ClinVar variation IDs (looked up 2026-12-18; all >= 2 review stars)
BENIGN_MISSENSE = [2446989, 1167295, 925751, 3213526, 188628, 381518, 226389,
                   1256312, 1169491, 2161449, 215678, 730660, 165247]
BENIGN_NONCODING = [3894649, 4787567, 2149619, 1287297, 2763269, 1292213, 3254527,
                    4684048, 4934660, 1545262, 1290884, 1284452, 2951536, 2918754, 3249871]
CARRIERS = [4818085, 4811574, 3721206]  # PAH, CFTR, GJB2: pathogenic, recessive, one copy

CASES = {
    "mva1_bub1b": {
        "title": "Boy with growth failure, microcephaly and mosaic aneuploidy",
        "sex": "male",
        "phenotype": "3-year-old boy with severe prenatal-onset growth retardation, microcephaly, "
                     "Dandy-Walker malformation and developmental delay. Karyotype of cultured "
                     "lymphocytes shows mosaic variegated aneuploidy (multiple trisomies and "
                     "monosomies in about 30% of cells) with premature chromatid separation.",
        "spikes": [(6760, "0/1"), (6768, "0/1")],
        "expected_gene": "BUB1B",
        "hpo_phrases": ["intrauterine growth retardation", "microcephaly", "Dandy-Walker malformation",
                        "global developmental delay", "premature chromatid separation"],
    },
    "dravet_scn1a": {
        "title": "Girl with fever-triggered seizures and developmental plateau",
        "sex": "female",
        "phenotype": "4-year-old girl. Prolonged febrile hemiclonic seizures from 6 months of age, "
                     "later afebrile myoclonic and generalized tonic-clonic seizures triggered by "
                     "fever and hot baths. Developmental plateau after age 2 and ataxic gait. "
                     "EEG normal at onset, later generalized spike-wave discharges.",
        "spikes": [(4292082, "0/1")],
        "expected_gene": "SCN1A",
        "hpo_phrases": ["febrile seizures", "focal hemiclonic seizure", "myoclonic seizure",
                        "bilateral tonic-clonic seizure", "developmental stagnation", "ataxia"],
    },
    "rett_mecp2": {
        "title": "Girl with regression after normal early development",
        "sex": "female",
        "phenotype": "3-year-old girl with normal development until 15 months, then regression: "
                     "loss of purposeful hand use and of spoken words, stereotypic hand-wringing, "
                     "deceleration of head growth, gait apraxia and episodic hyperventilation.",
        "spikes": [(2505626, "0/1")],
        "expected_gene": "MECP2",
        "hpo_phrases": ["developmental regression", "loss of purposeful hand use", "stereotypical hand wringing",
                        "acquired microcephaly", "gait apraxia", "episodic hyperventilation", "loss of speech"],
    },
}


def clinvar_titles(uids):
    """{uid: title} from ClinVar esummary."""
    titles = {}
    for i in range(0, len(uids), 50):
        time.sleep(0.4)
        res = request_json("clinvar", "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
                           params={"db": "clinvar", "retmode": "json", "tool": "raredx-agent",
                                   "id": ",".join(map(str, uids[i:i + 50]))})
        if not res["ok"]:
            sys.exit(res["error"])
        result = res["data"]["result"]
        titles.update({int(u): result[u]["title"] for u in result["uids"]})
    return titles


def resolve(uids):
    """{uid: {"variant_id", "gene", "title"}} via ClinVar title HGVS -> VEP."""
    titles = clinvar_titles(uids)
    hgvs = {}
    for uid, title in titles.items():
        m = TITLE_HGVS.match(title)
        if not m:
            sys.exit(f"cannot parse HGVS from ClinVar {uid}: {title}")
        hgvs[uid] = f"{m.group(1)}:{m.group(2)}"
    annotated = dict(zip(hgvs, annotate_variants(list(hgvs.values()))))
    out = {}
    for uid, a in annotated.items():
        if not a["ok"]:
            sys.exit(f"VEP failed for ClinVar {uid} ({hgvs[uid]}): {a['error']}")
        out[uid] = {"variant_id": a["variant_id"], "gene": a["gene_symbol"], "title": titles[uid]}
    return out


def genotype(variant_id, wanted, sex):
    """X-chromosome variants are hemizygous in males."""
    if variant_id.startswith("X-") and sex == "male":
        return "1"
    return wanted


def write_vcf(path, rows, sex):
    order = {str(i): i for i in range(1, 23)} | {"X": 23, "Y": 24, "MT": 25}
    rows = sorted(rows, key=lambda r: (order[r[0].split("-")[0]], int(r[0].split("-")[1])))
    lines = ["##fileformat=VCFv4.2", "##reference=GRCh38",
             "##comment=Synthetic spike-in demo case built from real ClinVar records. NOT a real patient.",
             '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
             "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tPATIENT"]
    for variant_id, gt, clinvar_id in rows:
        chrom, pos, ref, alt = variant_id.split("-")
        lines.append(f"{chrom}\t{pos}\tclinvar:{clinvar_id}\t{ref}\t{alt}\t.\tPASS\t.\tGT\t{genotype(variant_id, gt, sex)}")
    path.write_text("\n".join(lines) + "\n")


def main():
    all_uids = BENIGN_MISSENSE + BENIGN_NONCODING + CARRIERS + [u for c in CASES.values() for u, _ in c["spikes"]]
    resolved = resolve(all_uids)
    # background zygosity: alternate het / hom for benign variants, carriers always het
    background = [(u, "0/1" if i % 2 == 0 else "1/1") for i, u in enumerate(BENIGN_MISSENSE + BENIGN_NONCODING)]
    background += [(u, "0/1") for u in CARRIERS]

    for case_id, spec in CASES.items():
        folder = HERE / case_id
        folder.mkdir(exist_ok=True)
        variants = background + spec["spikes"]
        rows = [(resolved[u]["variant_id"], gt, u) for u, gt in variants]
        write_vcf(folder / "patient.vcf", rows, spec["sex"])
        hpo = [{"id": m["id"], "name": m["name"], "phrase": m["phrase"]}
               for m in map_phenotype(spec["hpo_phrases"]) if m.get("id")]
        case = {"id": case_id, "title": spec["title"],
                "phenotype": f"Sex: {spec['sex']}. {spec['phenotype']}",
                "variants_file": "patient.vcf", "expected_gene": spec["expected_gene"],
                "hpo_terms": hpo,
                "provenance": {
                    "note": "Synthetic case: shared background + spiked-in pathogenic variant(s). Not a patient.",
                    "spiked_in": [{"clinvar": f"VCV{u:09d}", **resolved[u]} for u, _ in spec["spikes"]],
                    "carriers_in_background": [{"clinvar": f"VCV{u:09d}", **resolved[u]} for u in CARRIERS],
                    "benign_background_clinvar_ids": [f"VCV{u:09d}" for u in BENIGN_MISSENSE + BENIGN_NONCODING],
                }}
        (folder / "case.json").write_text(json.dumps(case, indent=2) + "\n")
        print(f"{case_id}: {len(rows)} variants -> {folder / 'patient.vcf'} (expected gene {spec['expected_gene']})")
        for u, _ in spec["spikes"]:
            print(f"   spike: VCV{u:09d} {resolved[u]['gene']} {resolved[u]['variant_id']}  {resolved[u]['title'][:60]}")


if __name__ == "__main__":
    main()
