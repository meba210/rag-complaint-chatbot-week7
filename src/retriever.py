from sentence_transformers import SentenceTransformer
import chromadb

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Load ChromaDB collection
client = chromadb.Client()
collection = client.get_collection(name="complaints_sampled")

def retrieve(query: str, top_k: int = 5):
    """
    Embed query and retrieve top_k most similar chunks.
    Returns:
        - list of text chunks
        - list of metadata dictionaries
    """
    query_embedding = model.encode(query).tolist()
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )
    return results["documents"][0], results["metadatas"][0]
