
import sys
from pathlib import Path

import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent
SRC_DIR = PROJECT_DIR / "src"

sys.path.insert(0, str(SRC_DIR))

from rag_pipeline import RAGAssistant
from document_manager import add_pdf_document


st.set_page_config(
    page_title="Offline AI Document Assistant",
    page_icon="📄",
    layout="wide"
)


@st.cache_resource
def load_assistant():
    return RAGAssistant()


st.title("📄 Offline AI Document Assistant")

st.caption(
    "Upload PDFs and ask questions using locally running AI models."
)

st.divider()


# PDF Upload Section
st.header("1. Upload Documents")

uploaded_files = st.file_uploader(
    "Choose PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)

if st.button("Process Documents", type="primary"):

    if uploaded_files:

        for uploaded_file in uploaded_files:

            try:
                with st.spinner(
                    f"Processing {uploaded_file.name}..."
                ):
                    chunk_count = add_pdf_document(uploaded_file)

                st.success(
                    f"{uploaded_file.name}: "
                    f"{chunk_count} chunks indexed successfully."
                )

            except Exception as error:
                st.error(
                    f"Failed to process {uploaded_file.name}: {error}"
                )

        # Clear cached assistant so it reloads the updated FAISS index
        load_assistant.clear()

    else:
        st.warning("Please upload at least one PDF.")


st.divider()


# Question Answering Section
st.header("2. Ask Questions")

question = st.text_input(
    "Enter your question",
    placeholder="Example: What machine learning projects are listed?"
)

if st.button("Get Answer"):

    if question.strip():

        try:
            with st.spinner("Searching documents and generating answer..."):

                assistant = load_assistant()
                answer, sources = assistant.ask(question)

            st.subheader("AI Answer")
            st.write(answer)

            st.subheader("Sources")

            if sources:

                for source in sources:
                    st.write(
                        f"📄 {source['file']} "
                        f"— Page {source['page']}"
                    )

            else:
                st.info("No document sources were found.")

        except Exception as error:
            st.error(f"Something went wrong: {error}")

    else:
        st.warning("Please enter a question.")
