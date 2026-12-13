import sqlite3
import os
from pathlib import Path
from typing import Optional, List, Dict, Any

DB_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "amr_platform.db"

def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Provides a connection with row factory enabled."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn

def init_db(db_path: Path = DB_PATH):
    """Initializes the database schema with lineage tracking."""
    conn = get_connection(db_path)
    cursor = conn.cursor()

    # 1. Target Proteins (UniProt reference set)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS target_proteins (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        uniprot_id TEXT UNIQUE NOT NULL,
        entry_name TEXT,
        gene_name TEXT,
        protein_name TEXT NOT NULL,
        organism TEXT NOT NULL,
        taxonomy_id INTEGER,
        sequence TEXT NOT NULL,
        length INTEGER NOT NULL,
        function_summary TEXT,
        subcellular_location TEXT,
        is_essential INTEGER DEFAULT 0,
        evidence_level TEXT DEFAULT 'established', -- established | predicted | hypothesis
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    # 2. Resistance Determinants (CARD / AMRFinderPlus reference)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS resistance_genes (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        aro_accession TEXT UNIQUE, -- Antibiotic Resistance Ontology ID
        gene_name TEXT NOT NULL,
        drug_class TEXT NOT NULL, -- e.g., beta-lactam, aminoglycoside
        resistance_mechanism TEXT NOT NULL, -- e.g., antibiotic inactivation, efflux pump
        description TEXT,
        uniprot_id TEXT,
        evidence_level TEXT DEFAULT 'established',
        FOREIGN KEY (uniprot_id) REFERENCES target_proteins (uniprot_id)
    );
    """)

    # 3. Known Antibacterial Compounds (ChEMBL / PubChem reference)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS candidate_compounds (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        chembl_id TEXT UNIQUE,
        name TEXT NOT NULL,
        smiles TEXT NOT NULL,
        molecular_weight REAL,
        logp REAL,
        mechanism_of_action TEXT,
        target_protein_id TEXT,
        approval_status TEXT, -- approved | investigational | experimental
        evidence_level TEXT DEFAULT 'established',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (target_protein_id) REFERENCES target_proteins (uniprot_id)
    );
    """)

    # 4. Data Lineage and Provenance Log
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS data_provenance (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        dataset_name TEXT NOT NULL,
        source_url TEXT NOT NULL,
        version_date TEXT NOT NULL,
        record_count INTEGER NOT NULL,
        license TEXT NOT NULL,
        ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    conn.commit()
    conn.close()

if __name__ == "__main__":
    init_db()
    print(f"Database schema initialized successfully at: {DB_PATH}")
