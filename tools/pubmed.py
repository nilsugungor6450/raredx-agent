"""Tool: literature evidence from PubMed (NCBI E-utilities).

Gene/disease evidence (titles only):
  1. variant-specific: PMIDs that ClinVar submitters cited for this exact variant (elink clinvar_pubmed)
  2. variant-specific: PubMed search for the protein change ("Arg1645Gly" / "R1645G"); often empty,
     because abstracts rarely spell out the exact change, but strong evidence when it hits
  3. gene + disease: most relevant papers on the gene and the matching disease

Drug-repurposing scan (titles + abstracts):
  Targeted PubMed queries for repurposing / repositioning / off-label / approved-drug literature
  around the gene, disease and (optional) pathways. Abstracts are returned so the agent can
  propose drugs that literally appear in the paper text — not invent them.
Docs: https://www.ncbi.nlm.nih.gov/books/NBK25499/
"""
import re
import sys
import xml.etree.ElementTree as ET

from tools.ncbi import eutils, eutils_text

GENE_DISEASE_PAPERS = 5
REPURPOSE_PAPERS = 8
MIN_PAPERS = 3  # fewer hits than this -> retry with a broader disease name
AA = {"Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q", "Glu": "E", "Gly": "G",
      "His": "H", "Ile": "I", "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P", "Ser": "S",
      "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V", "Ter": "X"}
SIMPLE_CHANGE = re.compile(r"p\.\(?([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})\)?$")
REPURPOSE_TERMS = (
    'repurpos*[tiab] OR "drug reposition*"[tiab] OR "drug repositioning"[tiab] OR '
    '"off-label"[tiab] OR "off label"[tiab] OR "existing drug"[tiab] OR "approved drug"[tiab]'
)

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


def abstracts(pmids):
    """PMID -> abstract text via efetch XML. Structured abstracts are joined (all Label sections)."""
    if not pmids:
        return {}
    res = eutils_text("pubmed", "efetch.fcgi",
                      {"db": "pubmed", "id": ",".join(pmids), "rettype": "abstract"},
                      retmode="xml")
    if not res["ok"]:
        return {}
    try:
        root = ET.fromstring(res["data"])
    except ET.ParseError:
        return {}
    out = {}
    for article in root.findall(".//PubmedArticle"):
        pmid_el = article.find(".//PMID")
        if pmid_el is None or not pmid_el.text:
            continue
        parts = []
        for node in article.findall(".//Abstract/AbstractText"):
            label = node.attrib.get("Label")
            text = "".join(node.itertext()).strip()
            if not text:
                continue
            parts.append(f"{label}: {text}" if label else text)
        if parts:
            out[pmid_el.text] = " ".join(parts)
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


def _repurpose_queries(gene, disease=None, pathways=()):
    """Broad-but-targeted PubMed queries for drug-repurposing literature."""
    queries = [
        ("gene_repurposing", f"{gene}[tiab] AND ({REPURPOSE_TERMS})"),
        ("gene_therapy_drug",
         f'{gene}[tiab] AND (therap*[tiab] OR treatment[tiab] OR drug[tiab] OR pharmac*[tiab]) '
         f'AND (repurpos*[tiab] OR reposition*[tiab] OR inhibitor[tiab] OR agonist[tiab] OR '
         f'modulator[tiab] OR "small molecule"[tiab])'),
    ]
    for name in _disease_name_variants(disease)[:2]:
        queries.append(("disease_repurposing", f'"{name}"[tiab] AND ({REPURPOSE_TERMS})'))
        queries.append(("disease_approved_drug",
                        f'"{name}"[tiab] AND ("approved drug"[tiab] OR "clinical trial"[tiab] OR '
                        f'pharmacotherap*[tiab]) AND (treatment[tiab] OR therap*[tiab])'))
    for pathway in list(pathways)[:2]:
        short = pathway.split("(")[0].strip()
        if len(short) >= 12:
            queries.append(("pathway_repurposing",
                            f'"{short}"[tiab] AND ({REPURPOSE_TERMS}) AND '
                            f"(rare disease[tiab] OR orphan[tiab] OR {gene}[tiab])"))
    return queries


def find_repurposing_literature(gene, disease=None, pathways=()):
    """Scan PubMed for drug-repurposing / repositioning papers; return titles + abstracts.

    The agent may only propose a literature-suggested drug if that drug name appears in one
    of these abstracts or titles (enforced in finish_report).
    """
    buckets, all_pmids, query_log = {}, [], []
    for label, term in _repurpose_queries(gene, disease, pathways):
        hit = search(term, n=REPURPOSE_PAPERS)
        query_log.append({"bucket": label, "query": term, "total_papers": hit["count"],
                          "returned": len(hit["pmids"])})
        if not hit["pmids"]:
            continue
        buckets.setdefault(label, [])
        for pmid in hit["pmids"]:
            if pmid not in all_pmids:
                all_pmids.append(pmid)
            if pmid not in buckets[label]:
                buckets[label].append(pmid)

    details = summaries(all_pmids[:24])
    abs_map = abstracts(list(details))
    papers = []
    for pmid, meta in details.items():
        text = abs_map.get(pmid, "")
        paper = {**meta, "abstract": text[:1800] if text else None,
                 "buckets": [b for b, ids in buckets.items() if pmid in ids]}
        papers.append(paper)

    corpus = " ".join(
        f"{p.get('title') or ''} {p.get('abstract') or ''}" for p in papers).lower()
    return {
        "ok": True, "gene": gene, "disease": disease,
        "queries": query_log,
        "total_unique_papers": len(papers),
        "papers": papers,
        "drug_name_corpus": corpus,  # used by finish_report to ground literature-suggested drugs
        "source": "PubMed (NCBI E-utilities)",
        "note": "Hypotheses from literature only; cite the PMID. Not treatment advice.",
    }


def drug_mentioned_in_corpus(drug, corpus):
    """True if the drug name (or its salt-stripped base) appears in title/abstract text."""
    if not drug or not corpus:
        return False
    name = re.sub(r"\s+", " ", drug).strip().lower()
    if len(name) < 4:
        return False
    if name in corpus:
        return True
    base = re.sub(
        r"\s+(hydrochloride|hydrobromide|sodium|potassium|calcium|mesylate|besylate|"
        r"tosylate|tartrate|citrate|acetate|fumarate|maleate|succinate|phosphate|"
        r"sulfate|sulphate|chloride|bromide)$", "", name).strip()
    return len(base) >= 4 and base in corpus


if __name__ == "__main__":
    # python -m tools.pubmed SCN1A "Dravet syndrome" VCV004292082 p.Arg1645Gly
    # python -m tools.pubmed --repurpose SCN1A "Dravet syndrome"
    if sys.argv[1:2] == ["--repurpose"]:
        gene, disease = sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None
        r = find_repurposing_literature(gene, disease)
        print(f"{gene}: {r['total_unique_papers']} repurposing papers")
        for q in r["queries"]:
            print(f"  [{q['bucket']}] {q['total_papers']} total -> {q['returned']} kept")
        for p in r["papers"][:10]:
            abs_flag = "abs" if p.get("abstract") else "no-abs"
            print(f"  PMID {p['pmid']} ({p['year']}, {abs_flag}, {','.join(p['buckets'])}): {p['title']}")
        sys.exit(0)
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
