# Support RAG Copilot & Analytics Dashboard

A 100% local, zero-API-cost Retrieval-Augmented Generation (RAG) web application built with Python, ChromaDB, Sentence-Transformers, Ollama (llama3.2:3b), Streamlit, and SQLite.

## Key Features
- Local Document Ingestion: Upload and chunk PDFs dynamically from the Streamlit sidebar.
- Semantic Vector Search: Embeds document chunks locally using all-MiniLM-L6-v2 and stores them persistently in ChromaDB.
- Cited LLM Generation: Queries llama3.2:3b via Ollama with strict grounding instructions and page citations.
- Persistent Analytics Dashboard: Logs every query, checked page numbers, response latency, and user feedback to SQLite.

## Quickstart
1. python3.12 -m venv .venv && source .venv/bin/activate
2. pip install -r requirements.txt
3. ollama pull llama3.2:3b
4. streamlit run app.py
