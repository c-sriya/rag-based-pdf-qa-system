from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

from transformers import pipeline


# -----------------------------
# Load + Split PDF
# -----------------------------
def load_and_split(pdf_path):
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    return splitter.split_documents(docs)


# -----------------------------
# Vector Store
# -----------------------------
def create_vectorstore(docs):
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    return FAISS.from_documents(docs, embeddings)


# -----------------------------
# HF LLM (Local Pipeline)
# -----------------------------
def load_llm():
    return pipeline(
        "text-generation",
        model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        max_new_tokens=512,
        return_full_text = False
    )


# -----------------------------
# Helper: format retrieved docs
# -----------------------------
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


# -----------------------------
# RAG Chain (LCEL)
# -----------------------------
def build_rag_chain(vectorstore):
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    llm = load_llm()

    prompt = PromptTemplate.from_template(
        """
You are a helpful assistant.

Answer the question ONLY using the provided context.
If the answer is not present in the context, say:
"I cannot find this information in the provided document."

Do NOT use prior knowledge or make assumptions.

Context:
{context}

Question:
{question}

Give a clear and concise answer or summary.
"""
    )

    chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | (lambda x: llm(x.to_string())[0]["generated_text"])
        | StrOutputParser()
    )

    return chain