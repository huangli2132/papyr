"""Academic paper search tools — arXiv, Semantic Scholar, OpenAlex.

Standalone implementations without framework coupling.
Originally extracted from Yuxi agent toolkit.
"""

import os
import re
import time as _time
import xml.etree.ElementTree as ET

import requests


def arxiv_search(query: str, max_results: int = 5) -> dict:
    """Search arXiv for academic papers.

    Uses AND logic for multi-word queries and relevance-based sorting.
    Returns dict with keys: query, count, papers (list of dicts).
    Each paper: title, authors, published, url, abstract, source.
    """
    terms = query.strip().split()
    if len(terms) > 1:
        search_query = " AND ".join(f"all:{t}" for t in terms if t)
    else:
        search_query = f"all:{query}"

    url = "http://export.arxiv.org/api/query"
    params = {
        "search_query": search_query,
        "max_results": max_results,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }

    try:
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
    except requests.Timeout:
        return {"error": "arXiv request timeout"}
    except requests.ConnectionError:
        return {"error": "Cannot connect to arXiv"}
    except requests.RequestException as e:
        return {"error": f"arXiv request failed: {str(e)[:100]}"}
    except ET.ParseError as e:
        return {"error": f"arXiv response parse failed: {e}"}

    ns = "{http://www.w3.org/2005/Atom}"
    papers = []

    for entry in root.findall(f"{ns}entry"):
        def _find_text(tag):
            el = entry.find(f"{ns}{tag}")
            return el.text.strip() if el is not None and el.text else ""

        paper = {
            "title": _find_text("title"),
            "authors": ", ".join(
                a.find(f"{ns}name").text
                for a in entry.findall(f"{ns}author")
                if a.find(f"{ns}name") is not None and a.find(f"{ns}name").text
            ),
            "published": _find_text("published")[:10],
            "url": _find_text("id"),
            "abstract": _find_text("summary")[:400],
            "source": "arxiv",
        }
        papers.append(paper)

    return {"query": query, "count": len(papers), "papers": papers}


def semantic_scholar_search(query: str, limit: int = 10) -> dict:
    """Search Semantic Scholar for academic papers.

    Covers 200M+ papers with TLDR summaries and citation counts.
    Returns dict with keys: query, count, papers (list of dicts).
    Each paper: title, authors, year, abstract, tldr, citation_count, url, venue, source.
    """
    api_key = os.getenv("S2_API_KEY", "")
    url = "https://api.semanticscholar.org/graph/v1/paper/search"
    params = {
        "query": query,
        "limit": limit,
        "fields": "title,authors,abstract,year,citationCount,url,tldr,venue,externalIds",
    }
    headers = {}
    if api_key:
        headers["x-api-key"] = api_key

    max_retries = 3
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, params=params, headers=headers, timeout=15)
            if resp.status_code == 429:
                wait = 2 ** attempt
                if attempt < max_retries - 1:
                    _time.sleep(wait)
                    continue
                resp.raise_for_status()
            resp.raise_for_status()
            data = resp.json()
            break
        except requests.Timeout:
            return {"error": "Semantic Scholar request timeout"}
        except requests.ConnectionError:
            return {"error": "Cannot connect to Semantic Scholar"}
        except requests.RequestException as e:
            if attempt == max_retries - 1:
                return {"error": f"Semantic Scholar request failed: {str(e)[:100]}"}
            _time.sleep(2 ** attempt)

    papers = []
    for item in data.get("data", []):
        authors_list = item.get("authors") or []
        authors = ", ".join(a.get("name", "") for a in authors_list if a.get("name"))

        abstract = (item.get("abstract") or "")[:500]
        if not abstract:
            tldr_obj = item.get("tldr") or {}
            abstract = (tldr_obj.get("text") or "")[:500]

        paper = {
            "title": item.get("title", ""),
            "authors": authors,
            "published": str(item.get("year") or ""),
            "url": item.get("url", ""),
            "abstract": abstract,
            "source": "semantic_scholar",
            "citation_count": item.get("citationCount"),
            "tldr": (item.get("tldr") or {}).get("text", ""),
            "venue": item.get("venue", ""),
            "paper_id": item.get("paperId", ""),
            "year": item.get("year"),
        }
        papers.append(paper)

    return {"query": query, "count": len(papers), "papers": papers}


def _reconstruct_openalex_abstract(inverted_index: dict | None) -> str:
    """Reconstruct plain-text abstract from OpenAlex inverted index."""
    if not inverted_index:
        return ""
    positioned = []
    for word, positions in inverted_index.items():
        for pos in positions:
            positioned.append((pos, word))
    positioned.sort(key=lambda x: x[0])
    return " ".join(w for _, w in positioned)[:500]


def openalex_search(query: str, per_page: int = 10) -> dict:
    """Search OpenAlex for academic papers.

    Covers 250M+ scholarly works with high metadata completeness.
    Returns dict with keys: query, count, papers (list of dicts).
    Each paper: title, authors, published, url, abstract, citation_count, venue, source.
    """
    email = os.getenv("OPENALEX_EMAIL", "")
    url = "https://api.openalex.org/works"
    params = {
        "search": query,
        "per_page": per_page,
        "sort": "cited_by_count",
    }
    if email:
        params["mailto"] = email

    try:
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()
    except requests.Timeout:
        return {"error": "OpenAlex request timeout"}
    except requests.ConnectionError:
        return {"error": "Cannot connect to OpenAlex"}
    except requests.RequestException as e:
        return {"error": f"OpenAlex request failed: {str(e)[:100]}"}

    papers = []
    for item in data.get("results", []):
        authorships = item.get("authorships") or []
        authors = ", ".join(
            (a.get("author") or {}).get("display_name", "")
            for a in authorships
            if a.get("author", {}).get("display_name")
        )

        abstract = _reconstruct_openalex_abstract(item.get("abstract_inverted_index"))
        primary_location = item.get("primary_location") or {}

        paper = {
            "title": item.get("title", ""),
            "authors": authors,
            "published": item.get("publication_date", ""),
            "url": primary_location.get("landing_page_url", ""),
            "abstract": abstract,
            "source": "openalex",
            "citation_count": item.get("cited_by_count"),
            "paper_id": item.get("id", ""),
            "venue": (primary_location.get("source") or {}).get("display_name", "")
            if primary_location
            else "",
        }
        papers.append(paper)

    return {"query": query, "count": len(papers), "papers": papers}
