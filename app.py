import os
import sqlite3
import time
import chromadb
import ollama
import pandas as pd
import streamlit as st
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

# --- Page Config ---
st.set_page_config(page_title="Support RAG Copilot", page_icon="🤖", layout="wide")

DB_PATH = "analytics.db"
DOCS_DIR = "docs"
CHROMA_PATH = "chroma_db"
COLLECTION_NAME = "rag_docs"
LLM_MODEL = "llama3.2:3b"

os.makedirs(DOCS_DIR, exist_ok=True)

# --- SQLite Analytics ---
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS query_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            question TEXT,
            answer TEXT,
            pages_checked TEXT,
            latency_sec REAL,
            feedback TEXT
        )
    """)
    conn.commit()
    conn.close()

def log_query(question, answer, pages, latency):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "INSERT INTO query_logs (question, answer, pages_checked, latency_sec) VALUES (?, ?, ?, ?)",
        (question, answer, str(pages), round(latency, 2))
    )
    log_id = c.lastrowid
    conn.commit()
    conn.close()
    return log_id

def update_feedback(log_id, rating):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("UPDATE query_logs SET feedback = ? WHERE id = ?", (rating, log_id))
    conn.commit()
    conn.close()

init_db()

# --- Load Resources ---
@st.cache_resource
def load_embed_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

def get_chroma_collection():
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_or_create_collection(name=COLLECTION_NAME)

embed_model = load_embed_model()

# --- Ingest Uploaded PDF ---
def index_uploaded_pdf(uploaded_file):
    file_path = os.path.join(DOCS_DIR, uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    reader = PdfReader(file_path)
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

    chunks, metadatas, ids = [], [], []
    for page_num, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if not text.strip():
            continue
        for idx, chunk in enumerate(text_splitter.split_text(text)):
            chunks.append(chunk)
            metadatas.append({"source": file_path, "page": page_num + 1})
            ids.append(f"{uploaded_file.name}_p{page_num+1}_c{idx}")

    if not chunks:
        return 0

    embeddings = embed_model.encode(chunks).tolist()
    collection = get_chroma_collection()
    collection.upsert(documents=chunks, embeddings=embeddings, metadatas=metadatas, ids=ids)
    return len(chunks)

# --- RAG Query Function ---
def ask_rag(question: str, n_results: int = 5):
    start = time.time()
    collection = get_chroma_collection()
    query_embedding = embed_model.encode([question]).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=n_results)

    docs = results["documents"][0] if results["documents"] else []
    metas = results["metadatas"][0] if results["metadatas"] else []

    if not docs:
        return "No documents are indexed yet. Please upload a PDF in the sidebar.", [], [], 0.0

    context_parts = [f"[Page {m['page']} | {m['source']}]\n{d}" for d, m in zip(docs, metas)]
    context = "\n\n---\n\n".join(context_parts)

    prompt = f"""You are a precise, helpful AI assistant. Answer the user's question using ONLY the context provided below.

Strict formatting rules:
- Put EVERY item on its OWN separate line starting with "- ".
- NEVER put multiple items side by side on the same line.
- Put a blank line before the bullet list.
- Cite the page number inline like [Page 6].
- Do NOT copy raw figure captions verbatim.
- If the answer is not in the context, reply: "I cannot find that in the provided documents."

Example output format:
Here are the key points found in the document:

- Item one explanation [Page 6]
- Item two explanation [Page 6]
- Item three explanation [Page 6]

Context:
{context}

Question: {question}
Answer:"""

    response = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}]
    )
    latency = time.time() - start
    return response["message"]["content"], docs, metas, latency

# --- Sidebar: Document Manager ---
with st.sidebar:
    st.header("📄 Document Manager")
    uploaded_file = st.file_uploader("Upload a PDF to index", type=["pdf"])
    if uploaded_file and st.button("Index PDF", type="primary"):
        with st.spinner(f"Chunking & embedding `{uploaded_file.name}`..."):
            num_chunks = index_uploaded_pdf(uploaded_file)
            if num_chunks > 0:
                st.success(f"Indexed **{num_chunks}** chunks from `{uploaded_file.name}`!")
            else:
                st.error("No selectable text found in this PDF.")

    collection = get_chroma_collection()
    st.metric("Total Indexed Chunks", collection.count())
    st.divider()
    st.caption(f"Local LLM: `{LLM_MODEL}`\nEmbeddings: `all-MiniLM-L6-v2`")

# --- Main UI Tabs ---
st.title("🤖 Support RAG Copilot & Analytics")
tab_chat, tab_analytics = st.tabs(["💬 Chat Assistant", "📊 Analytics Dashboard"])

with tab_chat:
    st.caption("100% Local RAG powered by ChromaDB + Sentence-Transformers + Ollama")

    if "last_log_id" not in st.session_state:
        st.session_state.last_log_id = None
    if "last_result" not in st.session_state:
        st.session_state.last_result = None

    with st.form("query_form"):
        question = st.text_input(
            "Ask a question about your PDF:",
            placeholder="e.g., What metrics are used to evaluate RAG?"
        )
        n_results = st.slider("Number of chunks to retrieve (Top-K)", min_value=2, max_value=8, value=5)
        submitted = st.form_submit_button("Ask Copilot")

    if submitted and question.strip():
        with st.spinner("Searching documents and generating cited answer..."):
            answer, docs, metas, latency = ask_rag(question.strip(), n_results=n_results)
            pages = sorted(set(m["page"] for m in metas)) if metas else []
            log_id = log_query(question.strip(), answer, pages, latency)

            st.session_state.last_log_id = log_id
            st.session_state.last_result = (answer, docs, metas, pages, latency)

    if st.session_state.last_result:
        answer, docs, metas, pages, latency = st.session_state.last_result
        st.markdown("### Answer")
        st.markdown(answer)
        st.caption(f"Sources checked: Pages {pages} • Response time: {latency:.2f}s")

        col1, col2, _ = st.columns([1, 1, 6])
        with col1:
            if st.button("👍 Helpful"):
                update_feedback(st.session_state.last_log_id, "Helpful")
                st.success("Thanks for the feedback!")
        with col2:
            if st.button("👎 Not Helpful"):
                update_feedback(st.session_state.last_log_id, "Not Helpful")
                st.warning("Feedback logged.")

        with st.expander("View Retrieved Context Snippets"):
            for d, m in zip(docs, metas):
                st.markdown(f"**Page {m['page']}** (`{m['source']}`)")
                st.write(d)
                st.divider()

with tab_analytics:
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM query_logs ORDER BY id DESC", conn)
    conn.close()

    if df.empty:
        st.info("No queries logged yet. Ask a question in the Chat Assistant tab to see live analytics!")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Queries", len(df))
        c2.metric("Avg Latency", f"{df['latency_sec'].mean():.2f} s")
        rated = df[df["feedback"].notna()]
        helpful_pct = (rated["feedback"] == "Helpful").mean() * 100 if not rated.empty else 0
        c3.metric("Helpful Rate", f"{helpful_pct:.0f}%" if not rated.empty else "N/A")

        st.subheader("Query History")
        st.dataframe(df[["timestamp", "question", "pages_checked", "latency_sec", "feedback"]], use_container_width=True)
