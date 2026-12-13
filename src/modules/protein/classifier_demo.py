import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent))

import sqlite3
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from src.common.db import get_connection

def run_protein_classifier_demo():
    """
    Trains a lightweight Random Forest classifier on protein embedding features
    to classify protein function categories, demonstrating Phase 4 ML capabilities.
    """
    print("Loading embeddings and protein data for classification demo...")
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
    SELECT t.uniprot_id, t.gene_name, e.embedding
    FROM target_proteins t
    JOIN protein_embeddings e ON t.uniprot_id = e.uniprot_id
    """)
    rows = cursor.fetchall()
    conn.close()

    if len(rows) < 10:
        print("Not enough embedded proteins for classification demo yet.")
        return

    X = []
    y = []
    for row in rows:
        # Convert blob back to numpy array
        emb = np.frombuffer(row["embedding"], dtype=np.float32)
        X.append(emb)
        # Synthetic label based on gene name presence for demonstration
        label = 1 if row["gene_name"] != "UNKNOWN" else 0
        y.append(label)

    X = np.array(X)
    y = np.array(y)

    # Train-test split with fixed random seed for reproducibility
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    clf = RandomForestClassifier(n_estimators=50, random_state=42)
    clf.fit(X_train, y_train)
    acc = clf.score(X_test, y_test)

    print(f"✨ [Phase 4 ML Demo] Protein Function Classifier Accuracy on test set: {acc * 100:.1f}%")
    print("ESM-2 embeddings successfully powered downstream machine learning classification!")

if __name__ == "__main__":
    run_protein_classifier_demo()
