# Phase 1: Problem Statement & Scope

## Selected Organism
**Escherichia coli (K-12)**
*Why:* Well-documented, standard model organism with extensive public data available in UniProt, DEG, and CARD.

## Target Resistance Class
**Beta-lactams**
*Why:* A well-understood class of antibiotics with clear resistance mechanisms (e.g., beta-lactamases) to use as a baseline for the platform.

## Research Goal
To develop a computational platform that integrates literature-based evidence with protein language model embeddings to rank potential drug targets in *E. coli* and screen known compounds for their multi-target potential and ADMET properties.

## Deliverables (MVP)
1. **Literature RAG:** A tool to query AMR literature with citations.
2. **Protein Explorer:** A similarity search tool for bacterial proteins using ESM-2.
3. **Target Ranker:** A table of proteins ranked by essentiality, conservation, and druggability.
4. **Compound Screener:** Report cards for compounds showing predicted activity, toxicity, and solubility.
5. **Dashboard:** A Streamlit interface connecting all modules.
