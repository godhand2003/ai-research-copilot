import os
from typing import List, Tuple

import openai
import streamlit as st
from dotenv import load_dotenv

from arxiv_search import search_and_download_papers
from rag_pipeline import (
    CHROMA_DIR,
    DOCUMENTS_DIR,
    create_vector_db,
    load_documents_from_folder,
    load_vector_db,
    compare_papers,
    generate_research_notes,
)
from agent import answer_question, summarize_papers, get_llm


load_dotenv()
os.makedirs(DOCUMENTS_DIR, exist_ok=True)


def has_indexed_papers() -> bool:
    return os.path.isdir(CHROMA_DIR) and bool(os.listdir(CHROMA_DIR))


def missing_papers_notice() -> None:
    st.warning("No papers indexed yet. Upload PDFs or download them from arXiv first.")


def rate_limit_notice() -> None:
    st.error(
        "OpenAI rate limit or quota exceeded. Check the billing/limits of the key in "
        "OPENAI_API_KEY and try again."
    )


if not os.getenv("OPENAI_API_KEY"):
    st.sidebar.error("OPENAI_API_KEY is not set. Add it to a .env file before using the app.")


if "chat_history" not in st.session_state:
    st.session_state.chat_history: List[Tuple[str, str]] = []


st.sidebar.title("AI Research Copilot")
page = st.sidebar.radio(
    "Navigation",
    [
        "Upload Papers",
        "Search arXiv",
        "Ask Questions",
        "Compare Papers",
        "Research Notes",
    ],
)

st.title("AI Research Copilot")


if page == "Upload Papers":
    st.subheader("Upload research papers")
    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type="pdf",
        accept_multiple_files=True,
    )

    if uploaded_files and st.button("Process Papers"):
        for uploaded_file in uploaded_files:
            dest_path = os.path.join(DOCUMENTS_DIR, uploaded_file.name)
            with open(dest_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

        docs = load_documents_from_folder(DOCUMENTS_DIR)
        if not docs:
            st.error("No valid PDF documents found in the upload.")
        else:
            try:
                create_vector_db(docs)
                st.success("Research papers processed and stored in the vector database.")
            except openai.RateLimitError:
                rate_limit_notice()
            except Exception as e:
                st.error(f"An error occurred while indexing papers: {e}")


elif page == "Search arXiv":
    st.subheader("Search papers from arXiv")
    query = st.text_input("Enter research topic")
    max_results = st.number_input("Number of papers to download", 1, 10, 3)

    if st.button("Search and Add Papers"):
        if not query.strip():
            st.error("Please enter a topic to search.")
        else:
            try:
                papers = search_and_download_papers(query, max_results=int(max_results))
            except Exception as e:
                st.error(f"arXiv search failed: {e}")
                papers = []

            if papers:
                st.success(f"Downloaded {len(papers)} papers into the documents folder.")
            else:
                st.warning("No papers were downloaded for this query.")

            for paper in papers:
                title = paper["title"]
                path = paper["path"]
                st.write(title)

                # Offer direct download of the saved PDF to the user
                if os.path.exists(path):
                    with open(path, "rb") as f:
                        pdf_bytes = f.read()
                    st.download_button(
                        label="Download PDF",
                        data=pdf_bytes,
                        file_name=os.path.basename(path),
                        mime="application/pdf",
                        key=f"download_{os.path.basename(path)}",
                    )

            # Rebuild the vector DB with new papers
            docs = load_documents_from_folder(DOCUMENTS_DIR)
            if docs:
                try:
                    create_vector_db(docs)
                except openai.RateLimitError:
                    rate_limit_notice()
                except Exception as e:
                    st.error(f"An error occurred while indexing papers: {e}")


elif page == "Ask Questions":
    st.subheader("Ask a research question")
    user_question = st.text_input("Your question")

    col1, col2 = st.columns(2)
    with col1:
        ask_clicked = st.button("Ask")
    with col2:
        summarize_clicked = st.button("Summarize Papers")

    if ask_clicked:
        if not user_question:
            st.error("Please enter a question before asking.")
        elif not has_indexed_papers():
            missing_papers_notice()
        else:
            try:
                with st.spinner("Thinking..."):
                    answer, sources, updated_history = answer_question(
                        user_question, st.session_state.chat_history
                    )
                    st.session_state.chat_history = updated_history

                st.markdown("### Answer")
                st.write(answer)

                if sources:
                    st.markdown("### Sources")
                    st.code(sources)
            except openai.RateLimitError:
                rate_limit_notice()
            except Exception as e:
                st.error(f"An error occurred while answering the question: {e}")

    if summarize_clicked:
        if not has_indexed_papers():
            missing_papers_notice()
        else:
            try:
                with st.spinner("Summarizing papers..."):
                    summary = summarize_papers()
                st.markdown("### Summary of Papers")
                st.write(summary)
            except openai.RateLimitError:
                rate_limit_notice()
            except Exception as e:
                st.error(f"An error occurred while summarizing papers: {e}")

    if st.session_state.chat_history:
        st.markdown("### Conversation History")
        for idx, (q, a) in enumerate(st.session_state.chat_history, start=1):
            st.markdown(f"**Q{idx}:** {q}")
            st.markdown(f"**A{idx}:** {a}")


elif page == "Compare Papers":
    st.subheader("Compare research papers")
    if st.button("Compare Papers"):
        if not has_indexed_papers():
            missing_papers_notice()
        else:
            try:
                db = load_vector_db()
                llm = get_llm()
                with st.spinner("Comparing papers..."):
                    result = compare_papers(db, llm)
                st.markdown("### Comparison")
                st.write(result)
            except openai.RateLimitError:
                rate_limit_notice()
            except Exception as e:
                st.error(f"An error occurred while comparing papers: {e}")


elif page == "Research Notes":
    st.subheader("Generate research notes")
    if st.button("Generate Notes"):
        if not has_indexed_papers():
            missing_papers_notice()
        else:
            try:
                db = load_vector_db()
                llm = get_llm()
                with st.spinner("Generating notes..."):
                    notes = generate_research_notes(db, llm)
                st.markdown("### Research Notes")
                st.write(notes)
            except openai.RateLimitError:
                rate_limit_notice()
            except Exception as e:
                st.error(f"An error occurred while generating notes: {e}")