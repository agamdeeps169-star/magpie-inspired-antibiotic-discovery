import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st
from rdkit import Chem
from rdkit.Chem import Descriptors, Draw, rdMolDescriptors
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

API_URL = "http://localhost:8000"
DB_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "amr_platform.db"

EVIDENCE_STYLES = {
    "established": ("#10b981", "#022c22", "ESTABLISHED"),
    "predicted": ("#f59e0b", "#451a03", "PREDICTED"),
    "hypothesis": ("#ef4444", "#450a0a", "HYPOTHESIS"),
}

PRESET_COMPOUNDS = {
    "Penicillin G": "CC1(C(N2C(S1)C(C2=O)NC(=O)CC3=CC=CC=C3)C(=O)O)C",
    "Ampicillin": "CC1(C(N2C(S1)C(C2=O)NC(=O)C(C3=CC=CC=C3)N)C(=O)O)C",
    "Ciprofloxacin": "C1CC1N2C=C(C(=O)C3=CC(=C(C=C32)N4CCNCC4)F)C(=O)O",
    "Paracetamol Analogue": "CC(=O)NC1=CC=C(C=C1)O",
}


st.set_page_config(
    page_title="AMR AI Research Platform",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    """Applies cohesive dark scientific styling across cards, pills, and metrics."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }
        code, pre, .mono {
            font-family: 'JetBrains Mono', monospace !important;
        }
        .block-container {
            padding-top: 1.8rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }
        .hero-banner {
            background: linear-gradient(135deg, #0f172a 0%, #111c33 55%, #0c2235 100%);
            border: 1px solid #1e3a5f;
            border-radius: 16px;
            padding: 1.6rem 1.8rem;
            margin-bottom: 1.4rem;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
        }
        .hero-kicker {
            color: #38bdf8;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            margin-bottom: 0.35rem;
        }
        .hero-title {
            font-size: 2rem;
            font-weight: 700;
            color: #f8fafc;
            margin: 0 0 0.4rem 0;
            line-height: 1.2;
        }
        .hero-subtitle {
            color: #94a3b8;
            font-size: 0.96rem;
            margin: 0;
        }
        .kpi-card {
            background: linear-gradient(180deg, #0f172a 0%, #0b1220 100%);
            border: 1px solid #1e293b;
            border-top: 3px solid #38bdf8;
            border-radius: 12px;
            padding: 1rem 1.1rem;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.25);
        }
        .kpi-label {
            color: #94a3b8;
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            font-weight: 600;
        }
        .kpi-value {
            color: #f8fafc;
            font-size: 1.7rem;
            font-weight: 700;
            margin: 0.2rem 0;
        }
        .kpi-note {
            color: #64748b;
            font-size: 0.78rem;
        }
        .sci-card {
            background: #0f172a;
            border: 1px solid #1e293b;
            border-left: 5px solid #38bdf8;
            border-radius: 12px;
            padding: 1.15rem 1.3rem;
            margin-bottom: 0.9rem;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.28);
        }
        .sci-card h4 {
            margin: 0 0 0.35rem 0;
            color: #f8fafc;
        }
        .pill {
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            text-transform: uppercase;
        }
        .callout-box {
            background: rgba(56, 189, 248, 0.08);
            border: 1px solid rgba(56, 189, 248, 0.25);
            border-radius: 8px;
            padding: 0.65rem 0.85rem;
            margin-top: 0.75rem;
            color: #bae6fd;
            font-size: 0.88rem;
        }
        .warn-box {
            background: rgba(239, 68, 68, 0.1);
            border: 1px solid rgba(239, 68, 68, 0.32);
            border-radius: 8px;
            padding: 0.7rem 0.9rem;
            margin-top: 0.85rem;
            color: #fecaca;
            font-size: 0.88rem;
        }
        .module-tile {
            background: #0f172a;
            border: 1px solid #1e293b;
            border-radius: 12px;
            padding: 1rem 1.1rem;
            height: 100%;
        }
        .module-tile h5 {
            color: #38bdf8;
            margin: 0 0 0.35rem 0;
            font-size: 0.98rem;
        }
        .module-tile p {
            color: #94a3b8;
            font-size: 0.86rem;
            margin: 0;
            line-height: 1.45;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def evidence_pill_html(level: str) -> str:
    fg, bg, label = EVIDENCE_STYLES.get(
        (level or "hypothesis").lower(),
        ("#94a3b8", "#1e293b", (level or "UNKNOWN").upper()),
    )
    return (
        f"<span class='pill' style='color:{fg}; background:{bg}; "
        f"border:1px solid {fg};'>{label}</span>"
    )


def api_request(method: str, path: str, **kwargs: Any) -> Tuple[Optional[Any], Optional[str]]:
    """Makes an HTTP request to the FastAPI backend and returns (json_data, error_message)."""
    try:
        resp = requests.request(method, f"{API_URL}{path}", timeout=10, **kwargs)
        if resp.status_code == 200:
            return resp.json(), None
        return None, f"Backend returned HTTP {resp.status_code}: {resp.text}"
    except requests.RequestException as exc:
        return None, f"Could not reach FastAPI backend at {API_URL} ({exc})."


@st.cache_data(ttl=30)
def load_db_summary() -> Dict[str, Any]:
    """Loads summary counts, target lengths, and provenance records from SQLite."""
    summary: Dict[str, Any] = {
        "proteins": 0,
        "embeddings": 0,
        "papers": 0,
        "lengths": [],
        "provenance": [],
    }
    if not DB_PATH.exists():
        return summary
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    try:
        summary["proteins"] = conn.execute("SELECT COUNT(*) FROM target_proteins").fetchone()[0]
        summary["lengths"] = [
            r[0] for r in conn.execute("SELECT length FROM target_proteins").fetchall()
        ]
        tables = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        if "protein_embeddings" in tables:
            summary["embeddings"] = conn.execute(
                "SELECT COUNT(*) FROM protein_embeddings"
            ).fetchone()[0]
        if "literature_corpus" in tables:
            summary["papers"] = conn.execute(
                "SELECT COUNT(*) FROM literature_corpus"
            ).fetchone()[0]
        if "data_provenance" in tables:
            summary["provenance"] = [
                dict(r)
                for r in conn.execute(
                    "SELECT dataset_name, version_date, record_count, license, ingested_at "
                    "FROM data_provenance ORDER BY id DESC"
                ).fetchall()
            ]
    finally:
        conn.close()
    return summary


@st.cache_data(ttl=60)
def load_embedded_proteins() -> Tuple[pd.DataFrame, np.ndarray]:
    """Loads proteins with cached ESM-2 embeddings from SQLite."""
    if not DB_PATH.exists():
        return pd.DataFrame(), np.empty((0, 320), dtype=np.float32)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT t.uniprot_id, t.gene_name, t.protein_name, t.length, t.evidence_level, e.embedding
            FROM target_proteins t
            JOIN protein_embeddings e ON t.uniprot_id = e.uniprot_id
            ORDER BY t.gene_name
            """
        ).fetchall()
    finally:
        conn.close()

    if not rows:
        return pd.DataFrame(), np.empty((0, 320), dtype=np.float32)

    records = []
    vectors = []
    for row in rows:
        records.append(
            {
                "uniprot_id": row["uniprot_id"],
                "gene_name": row["gene_name"],
                "protein_name": row["protein_name"],
                "length": row["length"],
                "evidence_level": row["evidence_level"],
            }
        )
        vectors.append(np.frombuffer(row["embedding"], dtype=np.float32))
    return pd.DataFrame(records), np.vstack(vectors)


def compute_rdkit_profile(smiles: str) -> Tuple[Optional[Dict[str, Any]], Optional[Any], Optional[str]]:
    """Parses SMILES with RDKit and computes 2D image and physicochemical descriptors."""
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None, None, "Invalid SMILES string — RDKit could not parse this structure."

    mw = round(Descriptors.MolWt(mol), 2)
    logp = round(Descriptors.MolLogP(mol), 2)
    hbd = rdMolDescriptors.CalcNumHBD(mol)
    hba = rdMolDescriptors.CalcNumHBA(mol)
    tpsa = round(rdMolDescriptors.CalcTPSA(mol), 2)
    rot_bonds = rdMolDescriptors.CalcNumRotatableBonds(mol)

    violations = sum([mw > 500, logp > 5, hbd > 5, hba > 10])
    profile = {
        "mw": mw,
        "logp": logp,
        "hbd": hbd,
        "hba": hba,
        "tpsa": tpsa,
        "rot_bonds": rot_bonds,
        "lipinski_violations": violations,
    }
    img = Draw.MolToImage(mol, size=(360, 240))
    return profile, img, None


def render_sidebar(api_online: bool, summary: Dict[str, Any]) -> str:
    with st.sidebar:
        st.markdown("## 🧬 AMR AI Platform")
        st.caption("Escherichia coli (K-12) • Beta-Lactam Study")

        status_color = "#10b981" if api_online else "#ef4444"
        status_text = "API ONLINE" if api_online else "API OFFLINE"
        st.markdown(
            f"<span class='pill' style='color:{status_color}; background:rgba(15,23,42,0.9); "
            f"border:1px solid {status_color};'>{status_text}</span>",
            unsafe_allow_html=True,
        )
        st.markdown("")

        page = st.radio(
            "Workspace Modules",
            [
                "Overview & Health",
                "Literature RAG",
                "Protein Explorer & ML",
                "Target Ranker",
                "Compound Screener",
                "Consolidated Report",
            ],
        )

        st.markdown("---")
        st.markdown("**Local Corpus Snapshot**")
        st.caption(
            f"Proteins: **{summary['proteins']}** · "
            f"ESM-2 Vectors: **{summary['embeddings']}** · "
            f"Papers: **{summary['papers']}**"
        )

        st.markdown("---")
        st.markdown("**Evidence Classification**")
        st.markdown(
            f"{evidence_pill_html('established')} &nbsp; {evidence_pill_html('predicted')} &nbsp; {evidence_pill_html('hypothesis')}",
            unsafe_allow_html=True,
        )
        st.markdown("")
        st.caption("Computational research predictions only. Not experimentally validated.")
    return page


def render_overview(api_online: bool, root_info: Optional[Dict[str, Any]], summary: Dict[str, Any]) -> None:
    badge = (
        "<span class='pill' style='color:#10b981; background:#022c22; border:1px solid #10b981;'>Backend Healthy</span>"
        if api_online
        else "<span class='pill' style='color:#ef4444; background:#450a0a; border:1px solid #ef4444;'>Backend Offline</span>"
    )
    st.markdown(
        f"""
        <div class='hero-banner'>
            <div class='hero-kicker'>Target-and-Evidence Intelligence</div>
            <div style='display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;'>
                <h1 class='hero-title'>AMR AI Research Platform</h1>
                {badge}
            </div>
            <p class='hero-subtitle'>
                Integrating <b>UniProt E. coli K-12</b> sequences, <b>ESM-2 (8M)</b> embeddings,
                <b>citable AMR literature RAG</b>, and <b>RDKit</b> physicochemical compound profiling.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    cards = [
        (k1, "UniProt Targets", f"{summary['proteins']}", "E. coli K-12 reference set", "#38bdf8"),
        (k2, "ESM-2 Embeddings", f"{summary['embeddings']}", "320-dim protein vectors", "#10b981"),
        (k3, "Indexed Literature", f"{summary['papers']}", "Citable PubMed abstracts", "#a78bfa"),
        (k4, "API Status", "v" + str((root_info or {}).get("version", "1.0.0")), "FastAPI + SQLite", "#f59e0b"),
    ]
    for col, label, val, note, accent in cards:
        with col:
            st.markdown(
                f"""
                <div class='kpi-card' style='border-top-color:{accent};'>
                    <div class='kpi-label'>{label}</div>
                    <div class='kpi-value'>{val}</div>
                    <div class='kpi-note'>{note}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("### Platform Architecture")
    m1, m2, m3, m4 = st.columns(4)
    tiles = [
        (m1, "📚 Literature RAG", "Retrieves citable AMR abstracts with explicit Established vs. Hypothesis evidence tags."),
        (m2, "🧬 ESM-2 Explorer", "Projects 320-dim protein embeddings via PCA and performs cosine similarity search."),
        (m3, "🎯 Target Ranker", "Prioritizes bacterial proteins by gene annotation quality and embedding coverage."),
        (m4, "🧪 Compound Screener", "Renders 2D structures, RDKit Lipinski descriptors, and ADMET applicability warnings."),
    ]
    for col, title, desc in tiles:
        with col:
            st.markdown(
                f"<div class='module-tile'><h5>{title}</h5><p>{desc}</p></div>",
                unsafe_allow_html=True,
            )

    st.markdown("")
    left, right = st.columns([1.3, 1])
    with left:
        st.markdown("### E. coli K-12 Sequence Length Distribution")
        if summary["lengths"]:
            df_len = pd.DataFrame({"Sequence Length (aa)": summary["lengths"]})
            chart = (
                alt.Chart(df_len)
                .mark_bar(color="#38bdf8", cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                .encode(
                    x=alt.X("Sequence Length (aa):Q", bin=alt.Bin(maxbins=25), title="Sequence Length (amino acids)"),
                    y=alt.Y("count():Q", title="Protein Count"),
                    tooltip=[alt.Tooltip("count():Q", title="Proteins")],
                )
                .properties(height=280)
                .configure_view(strokeWidth=0)
            )
            st.altair_chart(chart, use_container_width=True)
        else:
            st.info("No protein sequences found in the local database.")

    with right:
        st.markdown("### Data Provenance")
        if summary["provenance"]:
            st.dataframe(pd.DataFrame(summary["provenance"]), use_container_width=True, hide_index=True)
        else:
            st.info("No provenance records logged yet.")

    if not api_online:
        st.warning("FastAPI backend is offline. Start it with `python src/api/main.py` to enable API-backed views.")


def render_literature_rag() -> None:
    st.markdown("## 📚 Literature Evidence Retrieval (RAG)")
    st.caption("Query the indexed AMR literature corpus with PMID citations and evidence labels.")

    if "rag_query" not in st.session_state:
        st.session_state.rag_query = "beta-lactam"

    q_cols = st.columns(4)
    presets = ["beta-lactam", "deep learning", "Escherichia coli", "antibiotic"]
    for idx, term in enumerate(presets):
        if q_cols[idx].button(f"🔎 {term}", use_container_width=True):
            st.session_state.rag_query = term

    c1, c2 = st.columns([4, 1])
    query = c1.text_input("Search AMR abstracts and titles", key="rag_query")
    top_k = c2.slider("Max results", min_value=1, max_value=10, value=3)

    if st.button("Retrieve Citable Evidence", type="primary"):
        papers, err = api_request("POST", "/api/rag/search", json={"query": query, "top_k": top_k})
        if err:
            st.error(err)
            return
        if not papers:
            st.info("No matching papers found for that query.")
            return

        for p in papers:
            pill = evidence_pill_html(p["evidence_level"])
            st.markdown(
                f"""
                <div class='sci-card' style='border-left-color:#10b981;'>
                    <div style='display:flex; justify-content:space-between; align-items:flex-start; gap:12px; flex-wrap:wrap;'>
                        <h4><span class='mono' style='color:#38bdf8;'>[PMID:{p['pmid']}]</span> {p['title']}</h4>
                        {pill}
                    </div>
                    <p style='color:#94a3b8; font-size:0.88rem; margin:0.25rem 0 0.75rem 0;'>
                        <b>{p['authors']}</b> · <i>{p['journal']}</i> ({p['year']}) · Relevance Score: <b>{p['relevance_score']}</b>
                    </p>
                    <p style='color:#e2e8f0; line-height:1.55; margin:0;'>{p['abstract']}</p>
                    <div class='callout-box'>
                        <b>Key Takeaway:</b> {p['established_hypotheses']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_protein_explorer() -> None:
    st.markdown("## 🧬 Protein Explorer & ESM-2 Embeddings")
    st.caption("Explore cached 320-dimensional ESM-2 (t6-8M) sequence vectors in 2D PCA space, find nearest neighbors, and train a live Random Forest demo.")

    df, vectors = load_embedded_proteins()
    if df.empty:
        st.warning("No cached ESM-2 embeddings found in `data/amr_platform.db`. Run `python src/modules/protein/embedder.py`.")
        return

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(vectors)
    var_explained = pca.explained_variance_ratio_ * 100
    plot_df = df.copy()
    plot_df["PC1"] = coords[:, 0]
    plot_df["PC2"] = coords[:, 1]
    plot_df["Size Class"] = np.where(
        plot_df["length"] >= plot_df["length"].median(), "Long (>= median)", "Short (< median)"
    )

    col_chart, col_sim = st.columns([1.35, 1])
    with col_chart:
        st.markdown(f"### ESM-2 Embedding Space ({len(df)} Proteins)")
        scatter = (
            alt.Chart(plot_df)
            .mark_circle(size=95, opacity=0.88)
            .encode(
                x=alt.X("PC1:Q", title=f"PC1 ({var_explained[0]:.1f}% var)"),
                y=alt.Y("PC2:Q", title=f"PC2 ({var_explained[1]:.1f}% var)"),
                color=alt.Color("Size Class:N", scale=alt.Scale(range=["#38bdf8", "#10b981"])),
                tooltip=["gene_name", "uniprot_id", "protein_name", "length"],
            )
            .properties(height=360)
            .interactive()
        )
        st.altair_chart(scatter, use_container_width=True)

    with col_sim:
        st.markdown("### Cosine Similarity Search")
        labels = [f"{r.gene_name} ({r.uniprot_id})" for r in df.itertuples()]
        selected_idx = st.selectbox(
            "Anchor protein",
            range(len(labels)),
            format_func=lambda i: labels[i],
        )
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        normed = vectors / np.maximum(norms, 1e-12)
        sims = normed @ normed[selected_idx]
        neighbor_df = df.copy()
        neighbor_df["similarity"] = np.round(sims, 4)
        neighbors = (
            neighbor_df.drop(index=selected_idx)
            .sort_values("similarity", ascending=False)
            .head(5)[["gene_name", "uniprot_id", "length", "similarity"]]
        )
        st.dataframe(neighbors, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("### Live Random Forest Classifier on Cached ESM-2 Vectors")
    st.write(
        "Trains a `RandomForestClassifier` (50 trees, 70/30 split) on the 50 cached 320-dimensional ESM-2 embeddings "
        "to predict whether a protein is above or below median sequence length."
    )
    if st.button("Train & Evaluate Classifier", type="primary"):
        median_len = df["length"].median()
        y = (df["length"] >= median_len).astype(int).to_numpy()
        X_train, X_test, y_train, y_test = train_test_split(
            vectors, y, test_size=0.3, random_state=42, stratify=y
        )
        clf = RandomForestClassifier(n_estimators=50, random_state=42)
        clf.fit(X_train, y_train)
        acc = clf.score(X_test, y_test)
        c1, c2, c3 = st.columns(3)
        c1.metric("Test Accuracy", f"{acc * 100:.1f}%")
        c2.metric("Train / Test Samples", f"{len(X_train)} / {len(X_test)}")
        c3.metric("Median Length Threshold", f"{int(median_len)} aa")


def render_target_ranker() -> None:
    st.markdown("## 🎯 Bacterial Target Analysis & Ranking")
    st.caption("Prioritized *E. coli* K-12 proteins scored by gene annotation and ESM-2 embedding availability.")

    c1, c2 = st.columns([1, 2])
    limit = c1.slider("Number of targets to load", min_value=5, max_value=50, value=15, step=5)
    search_filter = c2.text_input("Filter by gene or protein name", placeholder="e.g. thrA, dnaK, kinase...")

    targets, err = api_request("GET", f"/api/target/rank?limit={limit}")
    if err:
        st.error(err)
        return
    if not targets:
        st.info("No targets returned from backend.")
        return

    df = pd.DataFrame(targets)
    if search_filter.strip():
        mask = (
            df["gene_name"].str.contains(search_filter, case=False, na=False)
            | df["protein_name"].str.contains(search_filter, case=False, na=False)
            | df["uniprot_id"].str.contains(search_filter, case=False, na=False)
        )
        df = df[mask]

    if df.empty:
        st.warning("No targets matched your filter.")
        return

    m1, m2, m3 = st.columns(3)
    m1.metric("Displayed Targets", len(df))
    m2.metric("Mean Druggability Score", f"{df['druggability_score'].mean():.2f}")
    m3.metric("Top Score", f"{df['druggability_score'].max():.2f}")

    chart = (
        alt.Chart(df.head(15))
        .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
        .encode(
            x=alt.X("druggability_score:Q", scale=alt.Scale(domain=[0, 1.05]), title="Druggability Score"),
            y=alt.Y("gene_name:N", sort="-x", title="Gene"),
            color=alt.Color("druggability_score:Q", scale=alt.Scale(scheme="tealblues"), legend=None),
            tooltip=["gene_name", "uniprot_id", "protein_name", "length", "druggability_score"],
        )
        .properties(height=max(240, min(len(df), 15) * 24))
    )
    st.altair_chart(chart, use_container_width=True)

    with st.expander("View Target Table", expanded=True):
        st.dataframe(
            df[["gene_name", "uniprot_id", "protein_name", "length", "druggability_score", "evidence_level"]],
            use_container_width=True,
            hide_index=True,
        )

    for row in df.head(10).itertuples():
        pill = evidence_pill_html(row.evidence_level)
        st.markdown(
            f"""
            <div class='sci-card' style='border-left-color:#f59e0b;'>
                <div style='display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;'>
                    <h4><span class='mono' style='color:#f59e0b;'>{row.gene_name}</span> · {row.protein_name}</h4>
                    <div>{pill} &nbsp; <span class='pill' style='color:#0f172a; background:#f59e0b;'>Score {row.druggability_score}</span></div>
                </div>
                <p style='color:#94a3b8; font-size:0.86rem; margin:0.35rem 0;'>
                    UniProt: <code class='mono'>{row.uniprot_id}</code> · Length: <b>{row.length} aa</b>
                </p>
                <p style='color:#cbd5e1; font-size:0.88rem; margin:0;'><i>{row.reasoning}</i></p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_compound_screener() -> None:
    st.markdown("## 🧪 Candidate Compound Property Screener")
    st.caption("Combines FastAPI screening endpoints with live RDKit 2D structure rendering and Lipinski descriptors.")

    if "compound_name" not in st.session_state:
        st.session_state.compound_name = "Penicillin G"
    if "compound_smiles" not in st.session_state:
        st.session_state.compound_smiles = PRESET_COMPOUNDS["Penicillin G"]

    st.markdown("**Quick Presets:**")
    p_cols = st.columns(len(PRESET_COMPOUNDS))
    for idx, (preset_name, preset_smiles) in enumerate(PRESET_COMPOUNDS.items()):
        if p_cols[idx].button(preset_name, use_container_width=True):
            st.session_state.compound_name = preset_name
            st.session_state.compound_smiles = preset_smiles

    c_in1, c_in2 = st.columns([1, 2])
    name = c_in1.text_input("Compound Name", key="compound_name")
    smiles = c_in2.text_input("SMILES String", key="compound_smiles")

    if st.button("Screen Compound", type="primary"):
        profile, mol_img, mol_err = compute_rdkit_profile(smiles)
        if mol_err:
            st.error(mol_err)
            return

        data, err = api_request("POST", "/api/compound/screen", json={"smiles": smiles, "compound_name": name})
        if err:
            st.error(err)
            return

        left, right = st.columns([1, 1.5])
        with left:
            st.markdown("### 2D Structure")
            st.image(mol_img, caption=name, use_container_width=True)
            st.code(smiles, language="text")

        with right:
            pill = evidence_pill_html(data["evidence_level"])
            st.markdown(
                f"""
                <div class='sci-card' style='border-left-color:#38bdf8;'>
                    <div style='display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;'>
                        <h3 style='margin:0;'>{data['compound_name']}</h3>
                        {pill}
                    </div>
                    <p style='margin:0.65rem 0 0.35rem 0; color:#e2e8f0;'><b>Predicted Activity:</b> {data['predicted_activity']}</p>
                    <p style='margin:0; color:#cbd5e1;'><b>Toxicity Flag:</b> {data['toxicity_flag']}</p>
                    <div class='warn-box'>
                        <b>Applicability Domain:</b> {data['applicability_domain_warning']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Mol. Weight", f"{profile['mw']} Da")
            m2.metric("cLogP", f"{profile['logp']}")
            m3.metric("TPSA", f"{profile['tpsa']} Å²")
            m4.metric("Lipinski Viol.", f"{profile['lipinski_violations']}")

            m5, m6, m7, m8 = st.columns(4)
            m5.metric("Est. Solubility", f"{data['solubility_score_mg_ml']} mg/mL")
            m6.metric("SA Score", f"{data['synthetic_accessibility_score']}")
            m7.metric("H-Bond Donors", f"{profile['hbd']}")
            m8.metric("H-Bond Acceptors", f"{profile['hba']}")


def render_consolidated_report() -> None:
    st.markdown("## 📄 Consolidated Evidence Report")
    st.caption("Generates a unified JSON export combining target candidates and computational disclaimers.")

    organism = st.text_input("Organism identifier", value="escherichia_coli_k12")
    if st.button("Generate Consolidated Report", type="primary"):
        rep, err = api_request("GET", f"/api/reports/export/{organism}")
        if err:
            st.error(err)
            return

        st.success(f"Status: {rep.get('status', 'Ready')} — {rep.get('summary', '')}")
        if rep.get("top_targets"):
            st.dataframe(pd.DataFrame(rep["top_targets"]), use_container_width=True, hide_index=True)
        with st.expander("Raw JSON Payload", expanded=False):
            st.json(rep)

        st.download_button(
            "Download JSON Report",
            data=json.dumps(rep, indent=2),
            file_name=f"{organism}_amr_report.json",
            mime="application/json",
        )
        st.caption(rep.get("disclaimer", "Computational prediction only. Not experimentally validated."))


def main() -> None:
    inject_custom_css()
    summary = load_db_summary()
    root_info, root_err = api_request("GET", "/")
    api_online = root_err is None

    page = render_sidebar(api_online, summary)
    if page == "Overview & Health":
        render_overview(api_online, root_info, summary)
    elif page == "Literature RAG":
        render_literature_rag()
    elif page == "Protein Explorer & ML":
        render_protein_explorer()
    elif page == "Target Ranker":
        render_target_ranker()
    elif page == "Compound Screener":
        render_compound_screener()
    elif page == "Consolidated Report":
        render_consolidated_report()


if __name__ == "__main__":
    main()
