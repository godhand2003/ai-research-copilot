import os
import re
from typing import List, Dict

import arxiv
import requests


DOCUMENT_FOLDER = "documents"


def _slugify(title: str) -> str:
    """Turn a paper title into a filesystem-safe file name."""
    slug = re.sub(r"[^\w\-. ]", "", title).strip().replace(" ", "_")
    return (slug or "paper")[:150]


def search_and_download_papers(query: str, max_results: int = 3) -> List[Dict[str, str]]:
    """Search arXiv and download PDFs into the documents folder."""
    os.makedirs(DOCUMENT_FOLDER, exist_ok=True)

    client = arxiv.Client()
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )

    downloaded_papers: List[Dict[str, str]] = []

    for result in client.results(search):
        pdf_path = os.path.join(DOCUMENT_FOLDER, f"{_slugify(result.title)}.pdf")

        response = requests.get(result.pdf_url, timeout=60)
        response.raise_for_status()
        with open(pdf_path, "wb") as f:
            f.write(response.content)

        downloaded_papers.append(
            {
                "title": result.title,
                "path": pdf_path,
            }
        )

    return downloaded_papers
