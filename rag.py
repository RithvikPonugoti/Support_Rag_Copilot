import chromadb
import ollama
from sentence_transformers import SentenceTransformer

client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_collection(name="rag_docs")
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

LLM_MODEL = "llama3.2:3b"

def ask_rag(question: str, n_results: int = 5):
    query_embedding = embed_model.encode([question]).tolist()
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=n_results
    )

    docs = results["documents"][0]
    metas = results["metadatas"][0]

    context_parts = []
    for doc, meta in zip(docs, metas):
        context_parts.append(f"[Page {meta['page']} | {meta['source']}]\n{doc}")
    context = "\n\n---\n\n".join(context_parts)

    prompt = f"""You are a helpful AI assistant. Answer the user's question using ONLY the context provided below.
Cite the page number(s) in your answer (e.g., [Page 5]).
If the answer is not in the context, say "I cannot find that in the provided documents."

Context:
{context}

Question: {question}
Answer:"""

    response = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}]
    )

    return response["message"]["content"], docs, metas

if __name__ == "__main__":
    print(f"Local RAG Copilot ready (using {LLM_MODEL}). Type 'exit' to quit.")
    while True:
        q = input("\nAsk a question: ").strip()
        if q.lower() in ("exit", "quit", "q"):
            break
        if not q:
            continue

        print("\nThinking...")
        answer, docs, metas = ask_rag(q)
        pages = sorted(set(m["page"] for m in metas))
        print(f"\nAnswer:\n{answer}")
        print(f"\nSources checked: Pages {pages}")
        print("\n--- Retrieved Context Snippets ---")
        for d, m in zip(docs, metas):
            print(f"[Page {m['page']}] {d[:180].replace(chr(10), ' ')}...")
