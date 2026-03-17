import os
from typing import List, Dict

import arxiv


DOCUMENT_FOLDER = "documents"


def search_and_download_papers(query: str, max_results: int = 3) -> List[Dict[str, str]]:
    """Search arXiv and download PDFs into the documents folder."""
    os.makedirs(DOCUMENT_FOLDER, exist_ok=True)

    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )

    downloaded_papers: List[Dict[str, str]] = []

    for result in search.results():
        title_slug = result.title.replace(" ", "_").replace("/", "")
        pdf_path = os.path.join(DOCUMENT_FOLDER, f"{title_slug}.pdf")

        result.download_pdf(
            dirpath=DOCUMENT_FOLDER,
            filename=f"{title_slug}.pdf",
        )

        downloaded_papers.append(
            {
                "title": result.title,
                "path": pdf_path,
            }
        )

    return downloaded_papers