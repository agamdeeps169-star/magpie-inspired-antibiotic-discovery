import sys
from pathlib import Path
# Add project root to PYTHONPATH
sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent))

import torch
from transformers import AutoTokenizer, AutoModel
import sqlite3
import numpy as np
from src.common.db import get_connection

def generate_and_store_embeddings():
    """
    Generates ESM-2 (t6-8M model) embeddings for protein sequences
    stored in the database and saves them to a new table.
    """
    print("Loading ESM-2 model (t6-8M)...")
    # Using small ESM-2 model (8M parameters) for CPU-efficiency on a laptop
    model_name = "facebook/esm2_t6_8M_UR50D"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()

    conn = get_connection()
    cursor = conn.cursor()

    # Create table for embeddings if it doesn't exist
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS protein_embeddings (
        uniprot_id TEXT PRIMARY KEY,
        embedding BLOB NOT NULL,
        FOREIGN KEY (uniprot_id) REFERENCES target_proteins (uniprot_id)
    );
    """)

    # Fetch proteins without embeddings
    cursor.execute("""
    SELECT uniprot_id, sequence FROM target_proteins
    WHERE uniprot_id NOT IN (SELECT uniprot_id FROM protein_embeddings)
    LIMIT 50
    """)
    proteins = cursor.fetchall()

    if not proteins:
        print("No new proteins found to embed.")
        return

    print(f"Generating embeddings for {len(proteins)} proteins...")

    for prot in proteins:
        uniprot_id = prot["uniprot_id"]
        sequence = prot["sequence"]

        # Truncate sequence to avoid memory issues if needed (ESM-2 context window is large but finite)
        sequence = sequence[:1024]

        # Tokenize and run model
        inputs = tokenizer(sequence, return_tensors="pt")
        with torch.no_grad():
            outputs = model(**inputs)
            # Use mean pooling of the last hidden states
            embedding = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()

        # Serialize embedding as bytes
        embedding_blob = embedding.tobytes()

        cursor.execute("INSERT INTO protein_embeddings (uniprot_id, embedding) VALUES (?, ?)",
                       (uniprot_id, embedding_blob))
        print(f"Stored embedding for {uniprot_id}")

    conn.commit()
    conn.close()
    print("Phase 4: Protein Embedding generation complete.")

if __name__ == "__main__":
    generate_and_store_embeddings()
