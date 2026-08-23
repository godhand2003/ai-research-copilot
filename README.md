# AI Research Copilot

A Streamlit app that turns research papers into a searchable knowledge base: upload PDFs
or pull them from arXiv, index them in a local Chroma vector store, then ask questions,
summarize, compare papers, and generate structured notes with an OpenAI model.

## Setup

```bash
pip install -r requirements.txt
echo "OPENAI_API_KEY=sk-..." > .env
streamlit run app.py
```

## Pages

- **Upload Papers** – upload PDFs; they are stored in `documents/` and indexed.
- **Search arXiv** – search arXiv, download PDFs, and rebuild the index.
- **Ask Questions** – retrieval-augmented Q&A with sources and chat history, plus a paper summary.
- **Compare Papers** – contributions, method differences, and improvement ideas across the index.
- **Research Notes** – structured notes (key ideas, techniques, datasets, future work).

## Layout

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit UI and page routing |
| `rag_pipeline.py` | PDF loading, chunking, Chroma index, compare/notes prompts |
| `agent.py` | LLM client, Q&A with retrieval, summarization |
| `arxiv_search.py` | arXiv search and PDF download |

The vector store is written to `chroma_db/` and is rebuilt from scratch whenever papers are
processed, so re-indexing does not duplicate chunks.
