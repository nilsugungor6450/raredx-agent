"""Europe PMC REST: open abstracts / OA full-text snippets for repurposing papers.

Complements PubMed (which we already use for PMIDs + abstracts via efetch).
Europe PMC returns JSON and can attach OA full-text snippets when available.
https://europepmc.org/RestfulWebService
"""
import sys

from tools.http_cache import request_json

API = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
MAX_HITS = 8


def search(query, page_size=MAX_HITS):
    """Search Europe PMC; return papers with abstract and optional OA snippet."""
    res = request_json(
        "europepmc", API,
        params={
            "query": query,
            "format": "json",
            "resultType": "core",
            "pageSize": page_size,
            "sort": "RELEVANCE",
        },
    )
    if not res["ok"]:
        return {"ok": False, "error": res["error"], "papers": []}
    result = ((res["data"] or {}).get("resultList") or {}).get("result") or []
    papers = []
    for r in result:
        pmid = r.get("pmid") or r.get("id")
        abstract = r.get("abstractText") or ""
        # Some records expose a short OA full-text fragment
        ft = ""
        for section in r.get("fullTextUrlList", {}).get("fullTextUrl", []) or []:
            if section.get("availabilityCode") in ("OA", "Free"):
                ft = section.get("url") or ""
                break
        papers.append({
            "pmid": str(pmid) if pmid else None,
            "title": r.get("title"),
            "year": str(r.get("pubYear") or "")[:4] or None,
            "journal": r.get("journalTitle"),
            "abstract": abstract[:1800] if abstract else None,
            "is_oa": bool(r.get("isOpenAccess") == "Y" or ft),
            "oa_url": ft or None,
            "url": f"https://europepmc.org/article/MED/{pmid}" if pmid else r.get("id"),
        })
    return {
        "ok": True,
        "query": query,
        "hit_count": ((res["data"] or {}).get("hitCount")),
        "papers": papers,
        "source": "Europe PMC",
    }


def repurposing_search(gene, disease=None):
    """Targeted Europe PMC queries for drug repurposing literature.

    Avoid Lucene wildcards that some Europe PMC nodes reject; soft-fail on 5xx.
    """
    queries = [
        f'{gene} AND (repurposing OR "drug repositioning" OR "off-label")',
    ]
    if disease:
        queries.append(f'"{disease}" AND (repurposing OR "drug repositioning" OR therapy OR treatment)')
    papers, seen, query_log = [], set(), []
    for q in queries:
        hit = search(q)
        query_log.append({"query": q, "hit_count": hit.get("hit_count"), "ok": hit.get("ok")})
        if not hit.get("ok"):
            continue
        for p in hit["papers"]:
            key = p.get("pmid") or p.get("title")
            if key and key not in seen:
                seen.add(key)
                papers.append(p)
    corpus = " ".join(f"{p.get('title') or ''} {p.get('abstract') or ''}" for p in papers).lower()
    return {
        "ok": True, "gene": gene, "disease": disease, "queries": query_log,
        "papers": papers[:12], "drug_name_corpus": corpus, "source": "Europe PMC",
    }


if __name__ == "__main__":
    # python -m tools.europepmc SCN1A "Dravet syndrome"
    gene = sys.argv[1] if len(sys.argv) > 1 else "SCN1A"
    disease = sys.argv[2] if len(sys.argv) > 2 else "Dravet syndrome"
    r = repurposing_search(gene, disease)
    print(f"{gene}: {len(r['papers'])} Europe PMC papers")
    for p in r["papers"][:6]:
        print(f"  PMID {p['pmid']} ({p['year']}): {(p['title'] or '')[:90]}")
