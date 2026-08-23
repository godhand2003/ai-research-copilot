import os
from typing import List, Tuple

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document

from rag_pipeline import load_vector_db


load_dotenv()


def get_llm() -> ChatOpenAI:
    """Create a ChatOpenAI client using the API key from the environment."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set. Add it to your .env file.")
    return ChatOpenAI(model="gpt-3.5-turbo", temperature=0, api_key=api_key)


def _format_sources(docs: List[Document]) -> str:
    lines = []
    for i, d in enumerate(docs, start=1):
        source = d.metadata.get("source", "unknown")
        page = d.metadata.get("page", "N/A")
        lines.append(f"[{i}] {source} (page {page})")
    return "\n".join(lines)


def answer_question(question: str, chat_history: List[Tuple[str, str]]) -> Tuple[str, str, List[Tuple[str, str]]]:
    """
    Retrieve relevant chunks from the vector DB, answer with the LLM,
    and maintain simple conversation memory.

    Returns: (answer_text, sources_text, updated_history)
    """
    db = load_vector_db()
    docs = db.similarity_search(question, k=4)

    context = "\n\n".join(d.page_content for d in docs)
    sources_text = _format_sources(docs)

    history_str = ""
    if chat_history:
        turns = [f"User: {q}\nAssistant: {a}" for q, a in chat_history[-5:]]
        history_str = "\n\nPrevious conversation:\n" + "\n\n".join(turns)

    prompt = (
        "You are an AI research assistant. Use the provided context from research papers "
        "to answer the user's question. If the answer is not in the context, say you are "
        "not sure instead of hallucinating.\n\n"
        f"Context:\n{context}\n"
        f"{history_str}\n\n"
        f"Question: {question}\n\n"
        "Answer in a clear and concise way.\n"
        "At the end, refer to sources by their indices like [1], [2] when relevant."
    )

    llm = get_llm()
    resp = llm.invoke(prompt)
    answer = resp.content

    updated_history = chat_history + [(question, answer)]
    return answer, sources_text, updated_history


def summarize_papers() -> str:
    """Summarize the currently loaded papers using the LLM and vector DB."""
    db = load_vector_db()
    # Get a broad set of chunks to summarize over
    docs = db.similarity_search("main contributions of these research papers", k=10)
    context = "\n\n".join(d.page_content for d in docs)

    prompt = (
        "You are an expert research assistant. Based on the following context extracted "
        "from one or more research papers, provide a concise summary of the main goals, "
        "methods, and key findings.\n\n"
        f"Context:\n{context}\n\n"
        "Write the summary in 3–5 short paragraphs."
    )

    llm = get_llm()
    resp = llm.invoke(prompt)
    return resp.content