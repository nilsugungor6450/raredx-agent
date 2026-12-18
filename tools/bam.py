"""Alignment inputs: BAM / CRAM (and optional index).

RareDx triages *called* variants (VCF / HGVS). BAM and CRAM are accepted so the
agent and UI can record that an alignment was provided: sample IDs, reference
contigs, and read-group metadata via pysam when installed.

This module does **not** call variants from the alignment. Pair a BAM/CRAM with
a VCF (or HGVS list) for a full analysis.

Optional dependency: pysam  (pip install pysam)
"""
import sys
from pathlib import Path

ALIGNMENT_SUFFIXES = {".bam", ".cram"}
INDEX_SUFFIXES = {".bai", ".crai", ".csi"}


def is_alignment_path(path):
    name = Path(path).name.lower()
    if name.endswith(".bam") or name.endswith(".cram"):
        return True
    return False


def is_index_path(path):
    name = Path(path).name.lower()
    return any(name.endswith(s) for s in (".bai", ".crai", ".csi"))


def inspect_alignment(path):
    """Read BAM/CRAM header. Never raises; returns ok/error dict.

    Not exercised in the automated test suite (no sample BAM shipped).
    """
    path = Path(path)
    if not path.exists():
        return {"ok": False, "error": f"bam: file not found ({path.name})"}
    suffix = path.suffix.lower()
    if suffix not in ALIGNMENT_SUFFIXES:
        return {"ok": False, "error": f"bam: expected .bam or .cram, got {suffix}"}

    try:
        import pysam  # optional
    except ImportError:
        return {
            "ok": True,
            "format": suffix.lstrip("."),
            "path_name": path.name,
            "pysam": False,
            "note": ("BAM/CRAM accepted. Install pysam to read header metadata "
                     "(sample IDs, reference). Variant triage still needs a VCF or HGVS list."),
            "source": "alignment file",
        }

    try:
        mode = "rc" if suffix == ".cram" else "rb"
        with pysam.AlignmentFile(str(path), mode) as af:
            header = af.header.to_dict() if hasattr(af.header, "to_dict") else {}
            refs = []
            try:
                refs = list(af.references)[:12]
            except Exception:
                refs = [r["SN"] for r in (header.get("SQ") or [])[:12] if r.get("SN")]
            samples, platforms = [], set()
            for rg in header.get("RG") or []:
                if rg.get("SM"):
                    samples.append(rg["SM"])
                if rg.get("PL"):
                    platforms.add(rg["PL"])
            samples = list(dict.fromkeys(samples))
            return {
                "ok": True,
                "format": suffix.lstrip("."),
                "path_name": path.name,
                "pysam": True,
                "samples": samples,
                "platforms": sorted(platforms),
                "n_references": len(af.references) if af.references is not None else len(header.get("SQ") or []),
                "references_preview": refs,
                "sorted": bool(getattr(af, "is_sorted", False) or "SO" in (header.get("HD") or [{}])[0]),
                "note": ("Alignment header read. RareDx does not call variants from BAM/CRAM; "
                         "attach a GRCh38 VCF or HGVS list for triage."),
                "source": "pysam",
            }
    except Exception as exc:
        return {"ok": False, "error": f"bam: cannot open {path.name} ({type(exc).__name__}: {exc})"}


if __name__ == "__main__":
    # python -m tools.bam path/to/file.bam   (manual; not part of CI)
    result = inspect_alignment(sys.argv[1] if len(sys.argv) > 1 else "")
    print(result)
