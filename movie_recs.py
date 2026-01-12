import os
import pymongo
from sentence_transformers import SentenceTransformer

# ---------------- MongoDB Connection ----------------
MONGODB_URI = os.getenv("MONGODB_URI")

if not MONGODB_URI:
    raise RuntimeError("❌ MONGODB_URI environment variable is not set")

client = pymongo.MongoClient(MONGODB_URI)
db = client.sample_mflix
collection = db.movies

# ---------------- Load Sentence Transformer Model ----------------
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def generate_embedding(text: str):
    """
    Generate embedding vector for given text
    """
    return model.encode(text).tolist()

def index_movie_plots(limit: int = 300):
    """
    Generate and store embeddings for movie plots
    Run this function ONLY ONCE
    """
    print("🔄 Generating and storing embeddings...")

    for doc in collection.find({"plot": {"$exists": True}}).limit(limit):
        plot_text = doc["plot"][:500]  # limit text length

        embedding = generate_embedding(plot_text)

        collection.update_one(
            {"_id": doc["_id"]},
            {"$set": {"plot_embedding": embedding}}
        )

        print(f"✅ Indexed: {doc.get('title', 'Unknown')}")

    print("🎉 All embeddings stored successfully")

# ---------------- Run Once ----------------
if __name__ == "__main__":
    index_movie_plots()
