"""Tool: literature evidence from PubMed (NCBI E-utilities).

Three sources, strongest first:
  1. variant-specific: PMIDs that ClinVar submitters cited for this exact variant (elink clinvar_pubmed)
  2. variant-specific: PubMed search for the protein change ("Arg1645Gly" / "R1645G"); often empty,
     because abstracts rarely spell out the exact change, but strong evidence when it hits
  3. gene + disease: most relevant papers on the gene and the matching disease
Only titles, journals and years are returned: nothing is claimed about a paper beyond its title.
Docs: https://www.ncbi.nlm.nih.gov/books/NBK25499/
"""
import re
import sys

from tools.ncbi import eutils

GENE_DISEASE_PAPERS = 5
MIN_PAPERS = 3  # fewer hits than this -> retry with a broader disease name
AA = {"Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q", "Glu": "E", "Gly": "G",
      "His": "H", "Ile": "I", "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P", "Ser": "S",
      "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V", "Ter": "X"}
SIMPLE_CHANGE = re.compile(r"p\.\(?([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})\)?$")

def _eutils(endpoint, params):
    """PubMed query through the shared NCBI throttle (3 requests/second across all tools)."""
    return eutils("pubmed", endpoint, params)


def clinvar_citations(clinvar_accession):
    """'VCV000006760' -> PMIDs cited in ClinVar submissions for that variant."""
    uid = str(int(re.sub(r"\D", "", clinvar_accession.split(".")[0]) or 0))
    res = _eutils("elink.fcgi", {"dbfrom": "clinvar", "db": "pubmed", "id": uid, "linkname": "clinvar_pubmed"})
    if not res["ok"]:
        return []
    return [l for ls in res["data"].get("linksets", []) for db in ls.get("linksetdbs", [])
            for l in db.get("links", [])]


def search(term, n=GENE_DISEASE_PAPERS):
    res = _eutils("esearch.fcgi", {"db": "pubmed", "term": term, "retmax": n, "sort": "relevance"})
    if not res["ok"]:
        return {"count": 0, "pmids": [], "error": res["error"]}
    r = res["data"]["esearchresult"]
    return {"count": int(r.get("count", 0)), "pmids": r.get("idlist", [])}


def summaries(pmids):
    if not pmids:
        return {}
    res = _eutils("esummary.fcgi", {"db": "pubmed", "id": ",".join(pmids)})
    if not res["ok"]:
        return {}
    result = res["data"].get("result", {})
    out = {}
    for pmid in result.get("uids", []):
        s = result[pmid]
        out[pmid] = {"pmid": pmid, "title": s.get("title"), "journal": s.get("source"),
                     "year": (s.get("pubdate") or "")[:4],
                     "first_author": (s.get("authors") or [{}])[0].get("name"),
                     "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"}
    return out


def _protein_terms(protein):
    """'p.Arg1645Gly' -> ['Arg1645Gly', 'R1645G']; '' for frameshifts and other complex changes."""
    m = SIMPLE_CHANGE.match(protein or "")
    if not m or m.group(1) not in AA or m.group(3) not in AA:
        return []
    ref, pos, alt = m.groups()
    return [f"{ref}{pos}{alt}", f"{AA[ref]}{pos}{AA[alt]}"]


def _disease_name_variants(disease):
    """'mosaic variegated aneuploidy syndrome 1' -> [that, 'mosaic variegated aneuploidy'].
    Subtype names are rare in titles/abstracts; the umbrella name finds the literature."""
    if not disease:
        return []
    names = [disease.strip()]
    short = re.sub(r"(,?\s*(type\s*)?\d+[A-Z]?)$", "", disease.strip(), flags=re.IGNORECASE)
    short = re.sub(r"\s+syndrome$", "", short, flags=re.IGNORECASE).strip(" ,")
    if short and short.lower() != names[0].lower():
        names.append(short)
    return names


def find_literature(gene, disease=None, clinvar_accessions=(), proteins=()):
    """Literature for one candidate gene (and its variants)."""
    cited = list(dict.fromkeys(p for acc in clinvar_accessions for p in clinvar_citations(acc)))
    queries, protein_hits = [], []
    terms = [t for p in proteins for t in _protein_terms(p)]
    if terms:
        q = f"{gene}[tiab] AND ({' OR '.join(f'{t}[tiab]' for t in terms)})"
        queries.append(q)
        protein_hits = search(q)["pmids"]
    gene_disease = {"count": 0, "pmids": []}
    for name in _disease_name_variants(disease):
        q = f'{gene}[tiab] AND "{name}"[tiab]'
        queries.append(q)
        gene_disease = search(q)
        if gene_disease["count"] >= MIN_PAPERS:
            break
    if gene_disease["count"] < MIN_PAPERS:  # last resort: the gene's variant literature
        q = f"{gene}[tiab] AND (variant[tiab] OR mutation[tiab])"
        queries.append(q)
        gene_disease = search(q)

    details = summaries(list(dict.fromkeys(cited + protein_hits + gene_disease["pmids"])))
    pick = lambda ids: [details[i] for i in ids if i in details]  # noqa: E731
    return {
        "ok": True, "gene": gene, "disease": disease, "queries": queries,
        "cited_in_clinvar_for_this_variant": pick(cited),
        "mention_this_protein_change": pick(protein_hits),
        "gene_disease": {"total_papers": gene_disease["count"], "most_relevant": pick(gene_disease["pmids"])},
        "source": "PubMed (NCBI E-utilities)",
    }


if __name__ == "__main__":
    # python -m tools.pubmed SCN1A "Dravet syndrome" VCV004292082 p.Arg1645Gly
    gene, disease = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None
    accessions = [a for a in sys.argv[3:] if a.startswith("VCV")]
    proteins = [a for a in sys.argv[3:] if a.startswith("p.")]
    r = find_literature(gene, disease, accessions, proteins)
    for label, papers in [("cited in ClinVar for this variant", r["cited_in_clinvar_for_this_variant"]),
                          ("mention this protein change", r["mention_this_protein_change"]),
                          (f"gene + disease ({r['gene_disease']['total_papers']} papers in total)",
                           r["gene_disease"]["most_relevant"])]:
        print(f"== {label}: {len(papers)}")
        for p in papers:
            print(f"   PMID {p['pmid']} ({p['year']}, {p['journal']}): {p['title']}")
