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
    """The chosen sample's genotype as allele numbers: '0/1' -> ['0', '1']. None if absent."""
    if sample_col is None or len(cols) <= sample_col:
        return None
    keys = cols[8].split(":")
    if "GT" not in keys:
        return None
    values = cols[sample_col].split(":")
    gt_index = keys.index("GT")
    return re.split(r"[/|]", values[gt_index]) if gt_index < len(values) else None


def _zygosity(alleles, alt_number):
    """How many copies of ALT allele number `alt_number` the patient carries."""
    copies = alleles.count(str(alt_number))
    if copies == 0:
        return None  # 0/0 or ./. -> patient does not carry this allele
    if len(alleles) == 1:
        return "hemizygous"  # one copy only, e.g. chrX in a male
    return "homozygous" if copies == len(alleles) else "heterozygous"


def parse_vcf_lines(lines, sample=None, pass_only=True):
    """Parse VCF lines. Returns {"ok", "sample", "variants", "skipped", "warnings"}."""
    variants, warnings = [], []
    skipped = {"failed_filter": 0, "not_carried": 0, "unsupported_allele": 0, "malformed": 0}
    sample_col, sample_name = None, None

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
            if sample and sample not in samples:
                return {"ok": False, "error": f"vcf: sample '{sample}' not found, samples are {samples}"}
            if samples:
                sample_name = sample or samples[0]
                sample_col = 9 + samples.index(sample_name)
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
            variants.append({
                "variant": variant_id,
                "rsid": vcf_id if vcf_id.startswith("rs") else None,
                "filter": filter_value,
                "genotype": "/".join(alleles) if alleles else None,
                "zygosity": zygosity,
            })

    return {"ok": True, "format": "vcf", "sample": sample_name, "variants": variants,
            "skipped": skipped, "warnings": warnings}


def parse_list_lines(lines):
    """Plain list: one variant per line (HGVS or variant ID). Lines starting with # are comments."""
    entries = [ln.strip() for ln in lines if ln.strip() and not ln.startswith("#")]
    variants = [{"variant": normalize_variant_id(e) or e, "rsid": None, "filter": None,
                 "genotype": None, "zygosity": None} for e in entries]
    return {"ok": True, "format": "list", "sample": None, "variants": variants,
            "skipped": {}, "warnings": []}


def parse_variants_text(text, sample=None):
    """Decide from the content whether this is a VCF or a plain list, then parse it."""
    lines = text.splitlines()
    is_vcf = any(ln.startswith("##fileformat=VCF") or ln.startswith("#CHROM") for ln in lines[:500])
    return parse_vcf_lines(lines, sample) if is_vcf else parse_list_lines(lines)


def read_variants(path, sample=None):
    """Read a file from disk (.gz is decompressed). Never raises."""
    try:
        opener = gzip.open if str(path).endswith(".gz") else open
        with opener(path, "rt") as fh:
            text = fh.read()
    except (OSError, UnicodeDecodeError) as exc:
        return {"ok": False, "error": f"vcf: cannot read {path} ({type(exc).__name__}: {exc})"}
    return parse_variants_text(text, sample)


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
