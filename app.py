"""
app.py — SearchRAG Streamlit demo
Day 2 deliverable: run with `streamlit run app.py`
"""

import os, sys, time
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
from search.bm25     import BM25Retriever
from search.vector   import VectorRetriever
from search.fusion   import reciprocal_rank_fusion
from search.reranker import llm_rerank
from rag.generator   import generate_response

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="SearchRAG", page_icon="🔍", layout="wide")

# ── Load retrievers once ──────────────────────────────────────────────────────
@st.cache_resource
def load_retrievers():
    bm25   = BM25Retriever()
    vector = VectorRetriever()
    return bm25, vector

bm25_ret, vector_ret = load_retrievers()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Pipeline")
    pipeline   = st.radio("Retrieval", ["Hybrid (BM25 + Vector)", "BM25 only", "Vector only"])
    use_rerank = st.toggle("LLM Reranker (Claude)", value=True)
    use_rag    = st.toggle("RAG Answer (Claude)", value=True)
    top_k      = st.slider("Top K results", 1, 10, 5)

    st.divider()
    st.markdown("**Try these:**")
    examples = [
        "lightweight marathon racing shoe",
        "waterproof hiking boot wide feet",
        "thick non-slip yoga mat for hot yoga",
        "vegan protein powder under $30",
        "compression socks for long flights",
        "GPS watch long battery life",
        "foam roller for IT band recovery",
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True, key=ex):
            st.session_state.query = ex

    st.divider()
    st.caption("Built by Reddy Yakkanti · [GitHub](https://github.com/reddyyakkanti/searchrag)")

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("# 🔍 SearchRAG")
st.caption("Hybrid product search · BM25 + Vector + RRF + LLM Reranking + RAG")

# ── Search input ──────────────────────────────────────────────────────────────
query = st.text_input(
    "search",
    value=st.session_state.get("query", ""),
    placeholder="e.g. lightweight running shoe for marathon under $150",
    label_visibility="collapsed",
)

if not query:
    st.info("Type a query above or pick an example from the sidebar.")
    st.stop()

# ── Run pipeline ──────────────────────────────────────────────────────────────
with st.spinner("Searching..."):
    timings = {}

    # Stage 1: Retrieval
    t0 = time.time()
    if "BM25 only" in pipeline:
        candidates = bm25_ret.retrieve(query, top_k=20)
    elif "Vector only" in pipeline:
        candidates = vector_ret.retrieve(query, top_k=20)
    else:
        b = bm25_ret.retrieve(query, top_k=20)
        v = vector_ret.retrieve(query, top_k=20)
        candidates = reciprocal_rank_fusion([b, v], top_k=20)
    timings["retrieval"] = round((time.time() - t0) * 1000)

    # Stage 2: LLM Reranking
    if use_rerank:
        t1 = time.time()
        final = llm_rerank(query, candidates[:12], top_k=top_k)
        timings["reranker"] = round((time.time() - t1) * 1000)
    else:
        final = candidates[:top_k]
        timings["reranker"] = 0

    # Stage 3: RAG Generation
    if use_rag:
        t2 = time.time()
        answer = generate_response(query, final)
        timings["rag"] = round((time.time() - t2) * 1000)
    else:
        answer = None
        timings["rag"] = 0

timings["total"] = sum(timings.values())

# ── Latency bar ───────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
c1.metric("⚡ Total",     f"{timings['total']}ms")
c2.metric("🔎 Retrieval", f"{timings['retrieval']}ms")
c3.metric("🤖 Reranker",  f"{timings['reranker']}ms")
c4.metric("💬 RAG",       f"{timings['rag']}ms")

st.divider()

# ── RAG answer ────────────────────────────────────────────────────────────────
if answer:
    st.markdown("### 💬 Answer")
    st.success(answer)
    st.divider()

# ── Pipeline comparison toggle ────────────────────────────────────────────────
with st.expander("🔬 Show pipeline comparison (BM25 vs Vector vs Hybrid)", expanded=False):
    col_b, col_v, col_h = st.columns(3)

    b_results = bm25_ret.retrieve(query, top_k=5)
    v_results = vector_ret.retrieve(query, top_k=5)
    h_results = reciprocal_rank_fusion([
        bm25_ret.retrieve(query, top_k=20),
        vector_ret.retrieve(query, top_k=20)
    ], top_k=5)

    with col_b:
        st.markdown("**BM25 (keyword)**")
        for d in b_results:
            st.markdown(f"`{d['bm25_score']:.3f}` {d['title'][:40]}")

    with col_v:
        st.markdown("**Vector (semantic)**")
        for d in v_results:
            st.markdown(f"`{d['vector_score']:.3f}` {d['title'][:40]}")

    with col_h:
        st.markdown("**Hybrid RRF**")
        for d in h_results:
            st.markdown(f"`{d['rrf_score']:.5f}` {d['title'][:40]}")

st.divider()

# ── Product cards ─────────────────────────────────────────────────────────────
st.markdown(f"### 📦 Top {len(final)} results")

for i, doc in enumerate(final):
    rank = doc.get("llm_rank") or doc.get("rrf_rank") or i + 1
    score = doc.get("rrf_score") or doc.get("vector_score") or doc.get("bm25_score") or 0

    with st.container(border=True):
        h_col, p_col, r_col = st.columns([6, 1, 1])
        h_col.markdown(f"**#{rank} {doc['title']}**")
        p_col.markdown(f"**${doc['price']}**")
        r_col.markdown(f"⭐ {doc['rating']}")
        st.caption(f"{doc['category']}  ·  score: {score:.4f}")
        st.markdown(doc.get("text", "")[:300] + "...")
