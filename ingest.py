import os
import chromadb
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

# 1. Load all PDFs inside docs/ using pypdf directly (no deprecation warning!)
docs_dir = "docs"
pdf_files = [f for f in os.listdir(docs_dir) if f.lower().endswith(".pdf")]

if not pdf_files:
    print("No PDF found in docs/! Please drop a PDF file into the docs folder.")
    exit()

all_docs = []
for filename in pdf_files:
    pdf_path = os.path.join(docs_dir, filename)
    print(f"Loading: {pdf_path}")
    reader = PdfReader(pdf_path)
    for page_num, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            all_docs.append({
                "text": text,
                "metadata": {"source": pdf_path, "page": page_num + 1}
            })

print(f"Loaded {len(all_docs)} total pages.")

# 2. Split into overlapping chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = []
metadatas = []
for doc in all_docs:
    for chunk in text_splitter.split_text(doc["text"]):
        chunks.append(chunk)
        metadatas.append(doc["metadata"])

print(f"Split into {len(chunks)} chunks.")

# 3. Generate local embeddings with sentence-transformers
print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(chunks, show_progress_bar=True).tolist()

# 4. Save into ChromaDB
client = chromadb.PersistentClient(path="chroma_db")
collection_name = "rag_docs"
try:
    client.delete_collection(name=collection_name)
except Exception:
    pass

collection = client.create_collection(name=collection_name)
collection.add(
    documents=chunks,
    embeddings=embeddings,
    metadatas=metadatas,
    ids=[f"chunk_{i}" for i in range(len(chunks))]
)

print(f"Saved {collection.count()} chunks into chroma_db/ successfully!")
