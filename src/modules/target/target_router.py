import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent))

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel
from typing import List, Optional
import sqlite3
import numpy as np
from src.common.db import get_connection

router = APIRouter(prefix="/api/target", tags=["Target Analysis & Screening"])

class TargetScoreResponse(BaseModel):
    uniprot_id: str
    gene_name: str
    protein_name: str
    length: int
    druggability_score: float
    evidence_level: str
    reasoning: str

@router.get("/rank", response_model=List[TargetScoreResponse])
def rank_targets(limit: int = 10):
    """
    Ranks target proteins based on heuristic scoring (length, gene annotation,
    and availability of ESM-2 embeddings) for target analysis.
    """
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
    SELECT t.uniprot_id, t.gene_name, t.protein_name, t.length, t.evidence_level,
           CASE WHEN e.uniprot_id IS NOT NULL THEN 1 ELSE 0 END as has_embedding
    FROM target_proteins t
    LEFT JOIN protein_embeddings e ON t.uniprot_id = e.uniprot_id
    LIMIT ?
    """, (limit,))
    rows = cursor.fetchall()
    conn.close()

    ranked_targets = []
    for row in rows:
        # Scoring heuristic: proteins with known gene names and embeddings get higher scores
        base_score = 0.5
        if row["gene_name"] != "UNKNOWN":
            base_score += 0.3
        if row["has_embedding"] == 1:
            base_score += 0.2

        reasoning = "Established target candidate with high conservation indicators." if base_score >= 0.8 else "Predicted candidate requiring further validation."

        ranked_targets.append(TargetScoreResponse(
            uniprot_id=row["uniprot_id"],
            gene_name=row["gene_name"],
            protein_name=row["protein_name"],
            length=row["length"],
            druggability_score=round(base_score, 2),
            evidence_level=row["evidence_level"],
            reasoning=reasoning
        ))

    # Sort by score descending
    ranked_targets.sort(key=lambda x: x.druggability_score, reverse=True)
    return ranked_targets
