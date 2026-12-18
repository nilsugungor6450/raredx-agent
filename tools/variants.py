"""Variant ID helper shared by all tools.

Our common variant ID is "chrom-pos-ref-alt" on GRCh38, e.g. "15-40176672-C-T".
It is the format gnomAD uses, VEP can return it, and any VCF row maps to it.
"""
import re

_VARIANT_ID = re.compile(
    r"^(?:chr)?(\d{1,2}|X|Y|MT?)[-:](\d+)[-:]([ACGTN]+)[-:]([ACGTN]+)$", re.IGNORECASE
)


def normalize_variant_id(text):
    """'chr15:40176672:c:t' -> '15-40176672-C-T'. Returns None if text is not a variant ID."""
    match = _VARIANT_ID.match(text.strip())
    if not match:
        return None
    chrom, pos, ref, alt = (part.upper() for part in match.groups())
    if chrom == "M":
        chrom = "MT"
    return f"{chrom}-{pos}-{ref}-{alt}"
