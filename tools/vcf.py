"""Read a patient's variants from a VCF (or a plain list) into our common format.

Every variant becomes {"variant": "15-40176672-C-T", "zygosity": ..., ...}.
The "variant" string is what we send to VEP (a variant ID, or HGVS for plain lists).

Handles: .vcf and .vcf.gz, "chr" prefixes, multi-allelic rows, the patient's
genotype (first sample unless another is named), and PASS-only filtering.
parse_variants_text() works on text, so the UI can pass an uploaded file directly.
"""
import gzip
import re
import sys

from tools.variants import normalize_variant_id

GRCH37_HINT = re.compile(r"GRCh37|hg19|b37|hs37d5", re.IGNORECASE)


def _genotype(cols, sample_col):
    """The chosen sample's genotype as allele numbers: '0/1' -> ['0', '1']. None if absent/no-call."""
    if sample_col is None or len(cols) <= sample_col:
        return None
    keys = cols[8].split(":")
    if "GT" not in keys:
        return None
    values = cols[sample_col].split(":")
    gt_index = keys.index("GT")
    if gt_index >= len(values):
        return None
    alleles = re.split(r"[/|]", values[gt_index])
    if not alleles or any(a in (".", "") for a in alleles):
        return None  # ./. or partial no-call: not usable for segregation
    return alleles


def _zygosity(alleles, alt_number):
    """How many copies of ALT allele number `alt_number` the patient carries."""
    copies = alleles.count(str(alt_number))
    if copies == 0:
        return None  # 0/0 -> patient does not carry this allele
    if len(alleles) == 1:
        return "hemizygous"  # one copy only, e.g. chrX in a male
    return "homozygous" if copies == len(alleles) else "heterozygous"


def _carries(alleles, alt_number):
    """True if this sample carries at least one copy of ALT `alt_number`. None alleles -> False via caller."""
    return alleles is not None and str(alt_number) in alleles


def _trio_segregation(cols, sample_cols, alt_number):
    """Compare parental genotypes to the proband for one ALT allele.

    Returns None when trio roles are incomplete, else:
      {"mother": bool|None, "father": bool|None, "pattern": "de_novo"|"maternal"|"paternal"|
       "both_parents"|"unknown"}
    Missing / no-call parental genotypes become None (not counted as de novo).
    """
    if not sample_cols or "proband" not in sample_cols:
        return None
    mom_col, dad_col = sample_cols.get("mother"), sample_cols.get("father")
    if mom_col is None and dad_col is None:
        return None
    mom = _genotype(cols, mom_col) if mom_col is not None else None
    dad = _genotype(cols, dad_col) if dad_col is not None else None
    # Both parents must have a callable genotype to call de novo confidently.
    mom_has = _carries(mom, alt_number) if mom is not None else None
    dad_has = _carries(dad, alt_number) if dad is not None else None
    if mom_has is False and dad_has is False:
        pattern = "de_novo"
    elif mom_has is True and dad_has is True:
        pattern = "both_parents"
    elif mom_has is True:
        pattern = "maternal"
    elif dad_has is True:
        pattern = "paternal"
    else:
        pattern = "unknown"  # at least one parent no-call
    return {
        "mother": mom_has, "father": dad_has, "pattern": pattern,
        "mother_gt": "/".join(mom) if mom else None,
        "father_gt": "/".join(dad) if dad else None,
    }


def parse_vcf_lines(lines, sample=None, pass_only=True, trio=None):
    """Parse VCF lines. Returns {"ok", "sample", "variants", "skipped", "warnings", "trio"}.

    trio: optional {"proband", "mother", "father"} sample names from the VCF header.
    When set, each variant the proband carries gets a "segregation" field.
    """
    variants, warnings = [], []
    skipped = {"failed_filter": 0, "not_carried": 0, "unsupported_allele": 0, "malformed": 0}
    sample_col, sample_name = None, None
    sample_cols = {}  # role -> column index
    trio = trio or {}

    for line in lines:
        line = line.rstrip("\r\n")
        if not line.strip():
            continue
        if line.startswith("##"):
            if GRCH37_HINT.search(line) and not warnings:
                warnings.append("The VCF header mentions GRCh37/hg19 but all tools use GRCh38: "
                                "positions will not match. Lift the file over to GRCh38 first.")
            continue
        if line.startswith("#CHROM"):
            samples = line.split("\t")[9:]
            proband = trio.get("proband") or sample
            if proband and proband not in samples:
                return {"ok": False, "error": f"vcf: sample '{proband}' not found, samples are {samples}"}
            if samples:
                sample_name = proband or samples[0]
                sample_col = 9 + samples.index(sample_name)
            for role in ("proband", "mother", "father"):
                name = trio.get(role) if role != "proband" else sample_name
                if role == "proband":
                    name = sample_name
                elif not trio.get(role):
                    continue
                else:
                    name = trio[role]
                if name and name in samples:
                    sample_cols[role] = 9 + samples.index(name)
                elif role != "proband" and trio.get(role):
                    warnings.append(f"Trio {role} sample '{trio[role]}' not in VCF header; "
                                    "segregation not applied for that parent.")
            continue

        cols = line.split("\t")
        if len(cols) < 5:
            skipped["malformed"] += 1
            continue
        chrom, pos, vcf_id, ref, alts = cols[:5]
        filter_value = cols[6] if len(cols) > 6 else "."
        if pass_only and filter_value not in ("PASS", "."):
            skipped["failed_filter"] += 1
            continue

        alleles = _genotype(cols, sample_col)
        for alt_number, alt in enumerate(alts.split(","), start=1):
            variant_id = normalize_variant_id(f"{chrom}-{pos}-{ref}-{alt}")
            if variant_id is None:
                skipped["unsupported_allele"] += 1  # <DEL>, *, odd contigs, ...
                continue
            zygosity = _zygosity(alleles, alt_number) if alleles else None
            if alleles and zygosity is None:
                skipped["not_carried"] += 1
                continue
            entry = {
                "variant": variant_id,
                "rsid": vcf_id if vcf_id.startswith("rs") else None,
                "filter": filter_value,
                "genotype": "/".join(alleles) if alleles else None,
                "zygosity": zygosity,
            }
            seg = _trio_segregation(cols, sample_cols, alt_number)
            if seg:
                entry["segregation"] = seg
            variants.append(entry)

    return {"ok": True, "format": "vcf", "sample": sample_name, "variants": variants,
            "skipped": skipped, "warnings": warnings,
            "trio": {k: trio.get(k) for k in ("proband", "mother", "father") if trio.get(k)} or None}


def parse_list_lines(lines):
    """Plain list: one variant per line (HGVS or variant ID). Lines starting with # are comments."""
    entries = [ln.strip() for ln in lines if ln.strip() and not ln.startswith("#")]
    variants = [{"variant": normalize_variant_id(e) or e, "rsid": None, "filter": None,
                 "genotype": None, "zygosity": None} for e in entries]
    return {"ok": True, "format": "list", "sample": None, "variants": variants,
            "skipped": {}, "warnings": []}


def parse_variants_text(text, sample=None, trio=None):
    """Decide from the content whether this is a VCF or a plain list, then parse it."""
    lines = text.splitlines()
    is_vcf = any(ln.startswith("##fileformat=VCF") or ln.startswith("#CHROM") for ln in lines[:500])
    return parse_vcf_lines(lines, sample, trio=trio) if is_vcf else parse_list_lines(lines)


def read_variants(path, sample=None, trio=None):
    """Read a file from disk (.gz is decompressed). Never raises.

    trio: optional {"proband", "mother", "father"} sample names for segregation.
    """
    try:
        opener = gzip.open if str(path).endswith(".gz") else open
        with opener(path, "rt") as fh:
            text = fh.read()
    except (OSError, UnicodeDecodeError) as exc:
        return {"ok": False, "error": f"vcf: cannot read {path} ({type(exc).__name__}: {exc})"}
    return parse_variants_text(text, sample or (trio or {}).get("proband"), trio=trio)


if __name__ == "__main__":
    # python -m tools.vcf path/to/file.vcf [sample_name]
    result = read_variants(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
    if not result["ok"]:
        sys.exit(result["error"])
    print(f"format={result['format']}  sample={result['sample']}  variants={len(result['variants'])}")
    print(f"skipped={result['skipped']}")
    print(f"warnings={result['warnings']}")
    for v in result["variants"]:
        print(f"  {v['variant']:<20} genotype={v['genotype']}  {v['zygosity']}")
