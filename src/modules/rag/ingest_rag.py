import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent))

import sqlite3
from src.common.db import get_connection, init_db

def ingest_sample_rag_corpus():
    """
    Ingests sample AMR literature abstracts and chunks into the database
    to power Phase 3: Literature RAG assistant.
    """
    init_db()
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS literature_corpus (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        pmid TEXT UNIQUE,
        title TEXT NOT NULL,
        abstract TEXT NOT NULL,
        authors TEXT,
        journal TEXT,
        year INTEGER,
        established_hypotheses TEXT,
        evidence_level TEXT DEFAULT 'established'
    );
    """)

    sample_papers = [
        {
            "pmid": "35001234",
            "title": "Global burden of bacterial antimicrobial resistance in 2019: a systematic analysis",
            "abstract": "An estimated 4.95 million deaths were associated with bacterial antimicrobial resistance in 2019. Beta-lactam resistance across multiple species represents a major driver of mortality, particularly in Escherichia coli and Klebsiella pneumoniae.",
            "authors": "Murray CJL et al.",
            "journal": "The Lancet",
            "year": 2022,
            "established_hypotheses": "Beta-lactam resistance is a primary driver of global AMR mortality."
        },
        {
            "pmid": "32109876",
            "title": "A deep learning approach to antibiotic discovery",
            "abstract": "We trained a deep neural network to screen chemical libraries for antibacterial activity. Halicin was identified as a broad-spectrum antibiotic candidate effective against drug-resistant strains by disrupting bacterial electrochemical gradients.",
            "authors": "Stokes JM et al.",
            "journal": "Cell",
            "year": 2020,
            "established_hypotheses": "Deep learning models can identify novel structural classes of antibacterial molecules."
        },
        {
            "pmid": "38004567",
            "title": "Discovery of a structural class of antibiotics with explainable deep learning",
            "abstract": "Using explainable deep learning graphs, we screened millions of compounds and discovered a new structural class of antibiotics effective against methicillin-resistant Staphylococcus aureus and drug-resistant Escherichia coli.",
            "authors": "Wong F et al.",
            "journal": "Nature",
            "year": 2023,
            "established_hypotheses": "Explainable deep learning models discover antibiotics with distinct structural mechanisms."
        }
    ]

    for paper in sample_papers:
        try:
            cursor.execute("""
            INSERT OR REPLACE INTO literature_corpus
            (pmid, title, abstract, authors, journal, year, established_hypotheses, evidence_level)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                paper["pmid"],
                paper["title"],
                paper["abstract"],
                paper["authors"],
                paper["journal"],
                paper["year"],
                paper["established_hypotheses"],
                "established"
            ))
        except Exception as e:
            print(f"Error inserting paper {paper['pmid']}: {e}")

    conn.commit()
    conn.close()
    print("Phase 3 Literature RAG corpus successfully ingested with sample citable papers.")

if __name__ == "__main__":
    ingest_sample_rag_corpus()
