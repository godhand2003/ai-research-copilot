import os
import shutil
from typing import Iterable, List

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document


DOCUMENTS_DIR = "documents"
CHROMA_DIR = "chroma_db"


def load_documents_from_folder(folder_path: str = DOCUMENTS_DIR) -> List[Document]:
    """Load all PDF documents from a folder, with basic metadata."""
    all_docs: List[Document] = []

    if not os.path.isdir(folder_path):
        return []

    for filename in os.listdir(folder_path):
        if not filename.lower().endswith(".pdf"):
            continue

        file_path = os.path.join(folder_path, filename)
        loader = PyPDFLoader(file_path)
        docs = loader.load()

        for d in docs:
            d.metadata.setdefault("source", filename)
        all_docs.extend(docs)

    return all_docs


def split_documents(docs: Iterable[Document]) -> List[Document]:
    """Chunk documents into smaller pieces for better retrieval."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
    )
    return splitter.split_documents(list(docs))


def create_vector_db(docs: Iterable[Document], persist_directory: str = CHROMA_DIR) -> Chroma:
    """Create (or overwrite) a ChromaDB vector store from documents."""
    if os.path.isdir(persist_directory):
        shutil.rmtree(persist_directory)
    os.makedirs(persist_directory, exist_ok=True)

    chunks = split_documents(docs)
    embeddings = OpenAIEmbeddings()

    db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory,
    )

    return db


def load_vector_db(persist_directory: str = CHROMA_DIR) -> Chroma:
    """Load an existing ChromaDB vector store."""
    embeddings = OpenAIEmbeddings()

    db = Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings,
    )

    return db


def compare_papers(vector_db: Chroma, llm) -> str:
    """Compare multiple papers based on chunks in the vector DB."""
    docs = vector_db.similarity_search(
        "main contributions of these research papers", k=8
    )

    context = "\n\n".join(doc.page_content for doc in docs)

    prompt = f"""
You are an AI research assistant.
Using the context below, compare the research papers.
Explain:
1. Key contributions
2. Differences between methods
3. Advantages of each paper
4. Possible research improvements

Context:
{context}
"""

    response = llm.invoke(prompt)
    return response.content


def generate_research_notes(vector_db: Chroma, llm) -> str:
    """Generate structured research notes from the indexed papers."""
    docs = vector_db.similarity_search(
        "important concepts and methods in these research papers", k=6
    )

    context = "\n\n".join(doc.page_content for doc in docs)

    prompt = f"""
Create structured research notes from the following research papers.
Include:
- Key ideas
- Important techniques
- Important datasets
- Future research directions

Context:
{context}
"""

    response = llm.invoke(prompt)
    return response.content