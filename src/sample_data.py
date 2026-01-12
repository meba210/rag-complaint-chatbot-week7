import pandas as pd
from sentence_transformers import SentenceTransformer
import chromadb
from tqdm import tqdm
import os


os.makedirs("data/processed", exist_ok=True)


# Load filtered CSV

df = pd.read_csv("data/processed/filtered_complaints.csv")


#  Stratified Sampling

TARGET_PRODUCTS = ["Credit card", "Personal loan", "Savings account", "Money transfer"]

sampled_df = df.groupby("Product", group_keys=False).apply(
    lambda x: x.sample(min(len(x), 1000), random_state=42)
)

# Save sampled CSV
sampled_df.to_csv("data/processed/sample_complaints.csv", index=False)
print("Sampled CSV saved:", sampled_df.shape)


#  Chunking Function

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

def chunk_text(text):
    chunks = []
    start = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunks.append(text[start:end])
        start = end - CHUNK_OVERLAP
    return chunks

# Apply chunking
sampled_df['chunks'] = sampled_df['clean_narrative'].apply(chunk_text)

#  Embeddings

model = SentenceTransformer("all-MiniLM-L6-v2")


#  Create Vector Store

client = chromadb.Client()
collection = client.create_collection(name="complaints_sampled")

for idx, row in tqdm(sampled_df.iterrows(), total=len(sampled_df)):
    chunks = row['chunks']
    embeddings = model.encode(chunks)
    for i, emb in enumerate(embeddings):
        collection.add(
            documents=[chunks[i]],
            embeddings=[emb.tolist()],
            metadatas=[{
                "complaint_id": row.get("complaint_id", idx),
                "product": row["Product"],
                "issue": row.get("Issue", ""),
                "company": row.get("Company", "")
            }],
            ids=[f"{idx}_{i}"]
        )

# Persist vector store locally
client.persist()
print("Vector store created and persisted locally.")
