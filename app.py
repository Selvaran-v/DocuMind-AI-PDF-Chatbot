
from __future__ import annotations

import os
from uuid import uuid4

import chromadb
import streamlit as st
from openai import OpenAI, OpenAIError
from pypdf.errors import PdfReadError

from ai_providers import OllamaError, OllamaProvider, OpenAIProvider
from document_chat import generate_answer, index_documents, retrieve_context


# PAGE CONFIGURATION

st.set_page_config(
    page_title="DocuMind AI | Document Assistant",
    page_icon="📄",
    layout="wide"
)


# CUSTOM CSS

st.markdown("""
<style>

/* MAIN BACKGROUND */

.stApp {
    background: linear-gradient(135deg, #f8faff, #eef2ff);
    color: #172554;
}

.main .block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background: #ffffff;
    border-right: 1px solid #dbe4f0;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span {
    color: #263554;
}

/* HERO SECTION */

.hero {
    background: linear-gradient(120deg, #1e40af, #4f46e5, #7c3aed);
    padding: 40px;
    border-radius: 22px;
    margin-bottom: 30px;
    box-shadow: 0 10px 30px rgba(79, 70, 229, 0.18);
}

.hero h1 {
    color: #ffffff !important;
    font-size: 42px;
    font-weight: 800;
    margin-bottom: 12px;
}

.hero p {
    color: #eef2ff !important;
    font-size: 17px;
}

/* SECTION HEADINGS */

.section-title {
    color: #3730a3;
    font-size: 23px;
    font-weight: 800;
    margin-top: 25px;
    margin-bottom: 15px;
}

/* DASHBOARD CARDS */

.info-card {
    background: #ffffff;
    padding: 24px;
    border-radius: 18px;
    border: 1px solid #dbe4ff;
    min-height: 125px;
    box-shadow: 0 5px 18px rgba(30, 64, 175, 0.07);
}

.info-card h3 {
    color: #6366f1 !important;
    font-size: 16px;
    font-weight: 700;
    margin-bottom: 12px;
}

.info-card p {
    color: #172554 !important;
    font-size: 24px;
    font-weight: 800;
    margin: 0;
}

/* NORMAL TEXT */

.stMarkdown p,
.stMarkdown li {
    color: #263554;
    font-size: 16px;
    line-height: 1.8;
}

.stMarkdown h1,
.stMarkdown h2,
.stMarkdown h3,
.stMarkdown h4 {
    color: #312e81;
}

/* BUTTONS */

.stButton > button {
    background: linear-gradient(90deg, #4f46e5, #7c3aed);
    color: #ffffff !important;
    border: none;
    border-radius: 12px;
    font-weight: 700;
    padding: 12px 20px;
    transition: 0.2s ease;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #3730a3, #6d28d9);
    color: #ffffff !important;
    transform: translateY(-2px);
}

/* CHAT MESSAGES */

[data-testid="stChatMessage"] {
    background: #ffffff;
    border: 1px solid #dbe4ff;
    border-radius: 18px;
    padding: 20px;
    margin-bottom: 15px;
    box-shadow: 0 4px 14px rgba(30, 64, 175, 0.06);
}

/* CHAT ANSWER TEXT */

[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li {
    color: #172554 !important;
    font-size: 17px !important;
    line-height: 1.9 !important;
}

[data-testid="stChatMessage"] h1,
[data-testid="stChatMessage"] h2,
[data-testid="stChatMessage"] h3,
[data-testid="stChatMessage"] h4 {
    color: #4338ca !important;
    font-weight: 800 !important;
}

[data-testid="stChatMessage"] strong {
    color: #312e81 !important;
    font-weight: 800;
}

[data-testid="stChatMessage"] code {
    background: #eef2ff;
    color: #4338ca;
    padding: 3px 7px;
    border-radius: 5px;
}

/* CHAT INPUT */

[data-testid="stChatInput"] {
    background: #ffffff;
    border: 2px solid #c7d2fe;
    border-radius: 16px;
}

[data-testid="stChatInput"] textarea {
    color: #172554 !important;
    font-size: 16px !important;
}

/* FILE UPLOADER */

[data-testid="stFileUploader"] {
    background: #f8faff;
    border: 1px dashed #818cf8;
    border-radius: 15px;
    padding: 15px;
}

/* CONTAINERS */

[data-testid="stVerticalBlockBorderWrapper"] {
    background: #ffffff;
    border-radius: 18px;
    border-color: #dbe4ff;
}

/* ALERTS */

[data-testid="stAlert"] {
    border-radius: 12px;
}

/* DIVIDER */

hr {
    border-color: #dbe4ff;
}

/* FOOTER */

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# DATABASE

@st.cache_resource
def get_vector_database() -> chromadb.ClientAPI:
    return chromadb.EphemeralClient()


# SESSION STATE

st.session_state.setdefault("messages", [])
st.session_state.setdefault("collection_name", None)
st.session_state.setdefault("indexed_files", [])
st.session_state.setdefault("chunk_count", 0)


# SIDEBAR

with st.sidebar:

    st.markdown("## 📄 DocuMind AI")
    st.caption("Intelligent Document Assistant")

    st.divider()

    st.markdown("### ⚙️ AI Configuration")

    provider_choice = st.radio(
        "Select AI Provider",
        ["Local (Ollama)", "OpenAI"]
    )

    api_key = ""

    if provider_choice == "OpenAI":

        api_key = st.text_input(
            "OpenAI API Key",
            value=os.environ.get("OPENAI_API_KEY", ""),
            type="password"
        )

        st.caption("Your key is used for OpenAI requests.")

    else:

        st.success("Local AI selected")
        st.caption("Documents are processed using Ollama.")

    st.divider()

    st.markdown("### 🛠️ Technology Stack")

    st.markdown("""
- Python
- Streamlit
- ChromaDB
- Ollama
- Retrieval-Augmented Generation (RAG)
- PDF Text Extraction
""")

    st.divider()

    st.markdown("### 📌 Project")
    st.caption("AI-powered PDF Question Answering System")


# AI PROVIDER

def get_ai_provider() -> OllamaProvider | OpenAIProvider:

    if provider_choice == "OpenAI":
        return OpenAIProvider(OpenAI(api_key=api_key))

    return OllamaProvider()


# MAIN HEADER

st.markdown("""
<div class="hero">
<h1>📄 DocuMind AI</h1>
<p><b>Your Intelligent Document Assistant</b></p>
<p>Upload your PDF documents, explore their contents,
and get clear AI-powered answers from your documents.</p>
</div>
""", unsafe_allow_html=True)


# DASHBOARD METRICS

col1, col2, col3 = st.columns(3)

with col1:

    document_status = (
        "Documents Ready"
        if st.session_state.indexed_files
        else "Ready to Upload"
    )

    st.markdown(f"""
<div class="info-card">
<h3>📚 Document Status</h3>
<p>{document_status}</p>
</div>
""", unsafe_allow_html=True)

with col2:

    st.markdown(f"""
<div class="info-card">
<h3>📄 Indexed Documents</h3>
<p>{len(st.session_state.indexed_files)}</p>
</div>
""", unsafe_allow_html=True)

with col3:

    st.markdown(f"""
<div class="info-card">
<h3>🧩 Searchable Chunks</h3>
<p>{st.session_state.chunk_count}</p>
</div>
""", unsafe_allow_html=True)


# DOCUMENT UPLOAD

st.markdown(
    '<div class="section-title">📂 Upload Your Documents</div>',
    unsafe_allow_html=True
)

with st.container(border=True):

    st.markdown("### Add PDF Documents")

    st.caption(
        "Upload one or more PDF files to create your searchable knowledge base."
    )

    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="You can upload multiple text-based PDFs."
    )

    if st.button(
        "🚀 Process Documents",
        type="primary",
        disabled=not uploaded_files,
        use_container_width=True
    ):

        if provider_choice == "OpenAI" and not api_key:

            st.error("Please enter your OpenAI API key in the sidebar.")

        else:

            database = get_vector_database()
            new_collection_name = f"pdf_{uuid4().hex}"

            try:

                new_collection = database.create_collection(
                    name=new_collection_name
                )

                with st.spinner(
                    "Extracting PDF text and creating AI embeddings..."
                ):

                    chunk_count = index_documents(
                        [
                            (file.name, file.getvalue())
                            for file in uploaded_files
                        ],
                        new_collection,
                        get_ai_provider()
                    )

            except (
                ValueError,
                PdfReadError,
                OpenAIError,
                OllamaError
            ) as error:

                if new_collection_name in [
                    item.name for item in database.list_collections()
                ]:

                    database.delete_collection(
                        name=new_collection_name
                    )

                st.error(f"Could not process the PDFs: {error}")

            else:

                previous_collection = st.session_state.collection_name

                if previous_collection:

                    database.delete_collection(
                        name=previous_collection
                    )

                st.session_state.collection_name = new_collection_name

                st.session_state.indexed_files = [
                    file.name for file in uploaded_files
                ]

                st.session_state.chunk_count = chunk_count
                st.session_state.messages = []

                st.success(
                    f"Successfully indexed {len(uploaded_files)} PDF(s) "
                    f"into {chunk_count} searchable chunks."
                )

                st.rerun()


# INDEXED DOCUMENTS

if st.session_state.indexed_files:

    st.markdown(
        '<div class="section-title">✅ Indexed Documents</div>',
        unsafe_allow_html=True
    )

    with st.container(border=True):

        for filename in st.session_state.indexed_files:
            st.markdown(f"📄 **{filename}**")

        st.caption("Your documents are ready for AI-powered search.")


# SAMPLE QUESTIONS

st.markdown(
    '<div class="section-title">💡 Sample Questions</div>',
    unsafe_allow_html=True
)

with st.container(border=True):

    st.markdown("""
- What is the main information in this document?
- Summarize the important points.
- What technical skills are mentioned?
- Explain the projects described in this document.
""")


# CHAT SECTION

st.markdown(
    '<div class="section-title">💬 Chat With Your Documents</div>',
    unsafe_allow_html=True
)

if not st.session_state.collection_name:

    st.info(
        "Upload a PDF and click Process Documents to start chatting."
    )


# CHAT HISTORY

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# QUESTION INPUT

question = st.chat_input(
    "Ask anything about your uploaded documents...",
    disabled=not st.session_state.collection_name
)


# ANSWER GENERATION

if question:

    if provider_choice == "OpenAI" and not api_key:

        st.error("Please enter your OpenAI API key.")

    else:

        st.session_state.messages.append(
            {
                "role": "user",
                "content": question
            }
        )

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            try:

                with st.spinner(
                    "🔍 Searching documents and generating an answer..."
                ):

                    collection = get_vector_database().get_collection(
                        name=st.session_state.collection_name
                    )

                    provider = get_ai_provider()

                    context = retrieve_context(
                        question,
                        collection,
                        provider
                    )

                    answer = generate_answer(
                        question,
                        context,
                        provider
                    )

                st.markdown(answer)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer
                    }
                )

            except (
                ValueError,
                OpenAIError,
                OllamaError
            ) as error:

                st.error(f"Could not answer the question: {error}")


# FOOTER

st.divider()

st.markdown("""
<div style="
    text-align:center;
    color:#64748b;
    padding:20px;
">
<p><b>DocuMind AI</b> | Intelligent Document Assistant</p>
<p>Built with Python, Streamlit, ChromaDB and AI</p>
</div>
""", unsafe_allow_html=True)
