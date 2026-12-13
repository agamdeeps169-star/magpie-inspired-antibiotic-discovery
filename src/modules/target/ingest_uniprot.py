import sys
from pathlib import Path
# Add project root to PYTHONPATH
sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent))

import requests
import io
import time
from Bio import SeqIO
from src.common.db import get_connection, init_db

# E. coli K-12 reference proteome (UP000000625)
UNIPROT_PROTEOME_URL = "https://rest.uniprot.org/uniprotkb/stream?compressed=false&format=fasta&query=%28proteome%3AUP000000625%29"

def fetch_and_store_ecoli_proteome(limit: int = 500):
    """
    Downloads E. coli K-12 reference proteome from UniProt REST API in FASTA format,
    parses sequences, and stores them in SQLite with data provenance logging.
    Limit is set for rapid initial development; set to None or higher for full proteome.
    """
    print("Initializing database...")
    init_db()

    print(f"Fetching E. coli K-12 reference proteome from UniProt...")
    print(f"URL: {UNIPROT_PROTEOME_URL}")

    start_time = time.time()
    response = requests.get(UNIPROT_PROTEOME_URL, timeout=60)
    response.raise_for_status()

    fasta_data = response.text
    print(f"Downloaded FASTA data in {time.time() - start_time:.2f} seconds.")

    conn = get_connection()
    cursor = conn.cursor()

    count = 0
    records = list(SeqIO.parse(io.StringIO(fasta_data), "fasta"))
    print(f"Parsed {len(records)} total sequences from FASTA stream.")

    for record in records:
        if limit and count >= limit:
            break

        # UniProt FASTA header format: >db|accession|entry_name protein_name OS=... GN=... PE=... SV=...
        header_parts = record.id.split("|")
        uniprot_id = header_parts[1] if len(header_parts) > 1 else record.id
        entry_name = header_parts[2] if len(header_parts) > 2 else "UNKNOWN"

        description = record.description

        # Extract Gene Name (GN=...) if present
        gene_name = "UNKNOWN"
        if "GN=" in description:
            try:
                gene_name = description.split("GN=")[1].split()[0]
            except IndexError:
                pass

        # Clean protein name
        protein_name = description.split(" OS=")[0]
        if "|" in protein_name:
            protein_name = protein_name.split("|")[-1].strip()

        sequence = str(record.seq)
        length = len(sequence)

        try:
            cursor.execute("""
            INSERT OR REPLACE INTO target_proteins
            (uniprot_id, entry_name, gene_name, protein_name, organism, taxonomy_id, sequence, length, evidence_level)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                uniprot_id,
                entry_name,
                gene_name,
                protein_name,
                "Escherichia coli (K-12)",
                83333,
                sequence,
                length,
                "established"
            ))
            count += 1
        except Exception as e:
            print(f"Error inserting {uniprot_id}: {e}")

    # Log provenance
    cursor.execute("""
    INSERT INTO data_provenance (dataset_name, source_url, version_date, record_count, license)
    VALUES (?, ?, ?, ?, ?)
    """, (
        "UniProt E. coli K-12 Reference Proteome",
        UNIPROT_PROTEOME_URL,
        time.strftime("%Y-%m-%d"),
        count,
        "CC BY 4.0"
    ))

    conn.commit()
    conn.close()
    print(f"Successfully stored {count} protein records into SQLite database.")

if __name__ == "__main__":
    fetch_and_store_ecoli_proteome(limit=200) # Start with 200 for fast verification
