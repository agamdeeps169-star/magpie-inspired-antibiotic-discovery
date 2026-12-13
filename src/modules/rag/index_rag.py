import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent))

from sentence_transformers import SentenceTransformer
import numpy as np
import sqlite3
from src.common.db import get_connection

def build_rag_index():
    """
    Builds a simple numpy-based vector index for the literature corpus
    since faiss-cpu is not available.
    """
    print("Loading embedding model...")
    model = SentenceTransformer('all-MiniLM-L6-v2')

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT pmid, abstract FROM literature_corpus")
    papers = cursor.fetchall()

    if not papers:
        print("No papers to index.")
        return

    abstracts = [p["abstract"] for p in papers]
    pmids = [p["pmid"] for p in papers]

    print("Generating embeddings...")
    embeddings = model.encode(abstracts)

    # Save embeddings to a file for retrieval
    np.save(Path(__file__).resolve().parent.parent.parent.parent / "data" / "rag_embeddings.npy", embeddings)
    with open(Path(__file__).resolve().parent.parent.parent.parent / "data" / "rag_pmids.txt", "w") as f:
        f.write("\n".join(pmids))

    conn.close()
    print("Phase 3: Literature RAG index built and saved.")

if __name__ == "__main__":
    build_rag_index()
