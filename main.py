"""
main.py

Simple semantic search:
- Embed a corpus with sentence-transformers
- Build a nearest-neighbors index (cosine)
- Query the index for top-k similar items

Requirements:
    pip install sentence-transformers scikit-learn numpy

Usage:
    python main.py
"""

from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.neighbors import NearestNeighbors
import pickle
from typing import List, Tuple

# ---------- CONFIG ----------
EMBED_MODEL = "all-MiniLM-L6-v2"   # small, fast, good for semantic search
INDEX_FILE = "nn_index.pkl"        # optional: save/load index
EMB_FILE = "embeddings.npy"
DOCS_FILE = "docs.pkl"

# ---------- SAMPLE CORPUS ----------
DOCUMENTS = [
    "How to set up Adobe Commerce on a new server",
    "Troubleshooting checkout issues in Magento 2",
    "Best practices for writing unit tests in PHP",
    "Integrating OpenAI embeddings with a vector DB",
    "Optimizing GraphQL resolvers for performance",
    "Creating a RAG pipeline using embeddings and a retriever",
    "How to configure Redis and Varnish for Magento",
    "Guides for extending GraphQL type resolvers",
    "Writing clean, testable custom Magento modules",
    "A quick intro to vector similarity search with FAISS"
]

# ---------- EMBEDDING & INDEX FUNCTIONS ----------
def embed_texts(model: SentenceTransformer, texts: List[str]) -> np.ndarray:
    """
    Create embeddings for a list of texts. Returns a 2D numpy array (n_texts x dim).
    """
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True)
    # normalize embeddings so we can use cosine distance as 1 - dot(a,b)
    return embeddings

def build_nn_index(embeddings: np.ndarray, n_neighbors: int = 5) -> NearestNeighbors:
    """
    Build a NearestNeighbors index using cosine distance.
    """
    nn = NearestNeighbors(n_neighbors=n_neighbors, metric="cosine", algorithm="brute")
    nn.fit(embeddings)
    return nn

def save_index(nn: NearestNeighbors, embeddings: np.ndarray, docs: List[str]):
    """
    Save index and embeddings to disk (pickle/numpy).
    """
    with open(INDEX_FILE, "wb") as f:
        pickle.dump(nn, f)
    np.save(EMB_FILE, embeddings)
    with open(DOCS_FILE, "wb") as f:
        pickle.dump(docs, f)

def load_index() -> Tuple[NearestNeighbors, np.ndarray, List[str]]:
    """
    Load persisted index, embeddings and docs.
    """
    with open(INDEX_FILE, "rb") as f:
        nn = pickle.load(f)
    embeddings = np.load(EMB_FILE)
    with open(DOCS_FILE, "rb") as f:
        docs = pickle.load(f)
    return nn, embeddings, docs

def semantic_search(
    model: SentenceTransformer,
    nn: NearestNeighbors,
    docs: List[str],
    query: str,
    top_k: int = 5
) -> List[Tuple[str, float]]:
    """
    Return top_k (doc, score) pairs for the query. Score is cosine distance (lower is better).
    """
    q_emb = model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
    distances, indices = nn.kneighbors(q_emb, n_neighbors=top_k)
    results = []
    for dist, idx in zip(distances[0], indices[0]):
        results.append((docs[idx], float(dist)))
    return results

# ---------- MAIN (example run) ----------
def main():
    print("Loading embedding model:", EMBED_MODEL)
    model = SentenceTransformer(EMBED_MODEL)

    # Embed corpus
    print("Embedding corpus...")
    embeddings = embed_texts(model, DOCUMENTS)

    # Build NN index
    print("Building nearest-neighbors index...")
    nn = build_nn_index(embeddings, n_neighbors=5)

    # Optional: persist index and embeddings for reuse
    save_index(nn, embeddings, DOCUMENTS)
    print(f"Saved index -> {INDEX_FILE}, embeddings -> {EMB_FILE}, docs -> {DOCS_FILE}")

    # Example queries
    queries = [
        "How do I use embeddings for search?",
        "Magento checkout debugging tips",
        "unit testing PHP examples"
    ]

    for q in queries:
        print("\nQuery:", q)
        results = semantic_search(model, nn, DOCUMENTS, q, top_k=3)
        for doc, score in results:
            # convert cosine distance to similarity for readability
            similarity = 1 - score
            print(f"  - {doc} (similarity={similarity:.3f}, distance={score:.3f})")

if __name__ == "__main__":
    main()
