import chromadb
from sentence_transformers import SentenceTransformer

# 1. Connect to your saved ChromaDB and load the same embedding model
client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_collection(name="rag_docs")
model = SentenceTransformer("all-MiniLM-L6-v2")

# 2. Ask a question in a loop
while True:
    query = input("\nAsk a question about your PDF (or type 'exit' to quit): ").strip()
    if query.lower() in ("exit", "quit", "q"):
        break
    if not query:
        continue

    # Turn the question into an embedding vector
    query_embedding = model.encode([query]).tolist()

    # Retrieve the top 3 most relevant chunks
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=3
    )

    print("\n--- TOP 3 MATCHING CHUNKS ---")
    for i, (doc, meta, dist) in enumerate(
        zip(results["documents"][0], results["metadatas"][0], results["distances"][0]), 1
    ):
        print(f"\n[{i}] Source: {meta['source']} | Page: {meta['page']} | Distance: {dist:.4f}")
        print(doc[:350].replace("\n", " ") + "...")
