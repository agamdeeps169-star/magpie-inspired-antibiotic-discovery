import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent))

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel
from typing import List, Optional
from src.common.db import get_connection

router = APIRouter(prefix="/api/rag", tags=["Literature RAG"])

class SearchQuery(BaseModel):
    query: str
    top_k: int = 3

class LiteratureResult(BaseModel):
    pmid: str
    title: str
    abstract: str
    authors: str
    journal: str
    year: int
    established_hypotheses: str
    evidence_level: str
    relevance_score: float

@router.post("/search", response_model=List[LiteratureResult])
def search_literature(payload: SearchQuery):
    """
    Performs keyword/semantic-like retrieval over the AMR literature corpus
    and returns citable sources with established vs hypothesis labels.
    """
    conn = get_connection()
    cursor = conn.cursor()

    # Simple keyword match or retrieve all for scoring demo
    cursor.execute("SELECT * FROM literature_corpus")
    rows = cursor.fetchall()
    conn.close()

    results = []
    q_lower = payload.query.lower()

    for row in rows:
        abstract_text = row["abstract"].lower()
        title_text = row["title"].lower()

        # Basic scoring heuristic based on keyword overlap
        score = 0.0
        for word in q_lower.split():
            if word in abstract_text:
                score += 1.0
            if word in title_text:
                score += 2.0

        # Include if it matches or as a fallback if query is broad
        if score > 0 or len(q_lower.strip()) == 0:
            results.append(LiteratureResult(
                pmid=row["pmid"],
                title=row["title"],
                abstract=row["abstract"],
                authors=row["authors"],
                journal=row["journal"],
                year=row["year"],
                established_hypotheses=row["established_hypotheses"],
                evidence_level=row["evidence_level"],
                relevance_score=score if score > 0 else 0.5
            ))

    # Sort by relevance
    results.sort(key=lambda x: x.relevance_score, reverse=True)
    return results[:payload.top_k]
