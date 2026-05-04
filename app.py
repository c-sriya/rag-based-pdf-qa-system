import streamlit as st
import tempfile

from rag_pipeline import load_and_split, create_vectorstore, ask_question

st.set_page_config(page_title="RAG PDF Summarizer", layout="wide")

st.title("📄 RAG-Based PDF Summarizer")

uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        pdf_path = tmp.name

    st.info("Processing PDF...")

    docs = load_and_split(pdf_path)
    vectorstore = create_vectorstore(docs)

    st.success("Ready!")

    query = st.text_input("Ask a question or request summary:")

    if query:
        with st.spinner("Generating response..."):
            result = ask_question(vectorstore, query)

        st.subheader("Result:")
        st.write(result)