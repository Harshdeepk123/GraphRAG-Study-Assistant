"""
GraphRAG Study Assistant
------------------------
A retrieval-augmented generation demo that goes beyond plain RAG:

1. Vector search finds the chunks most semantically similar to the query.
2. A concept graph over the knowledge base is then traversed one hop out
   from those chunks, pulling in related-but-not-obviously-worded content
   that pure similarity search would miss.
3. The combined context (direct matches + graph-expanded neighbors) is
   passed to the generator.
4. An interactive graph shows exactly which nodes were used and why.
"""

import json
import os
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()  # picks up ANTHROPIC_API_KEY from a local .env file, if present

import numpy as np
import networkx as nx
import streamlit as st
import plotly.graph_objects as go
from pyvis.network import Network
from sentence_transformers import SentenceTransformer
import faiss
import streamlit.components.v1 as components

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DATA_DIR = Path(__file__).parent / "data"
KB_PATH = DATA_DIR / "knowledge_base.json"
GRAPH_PATH = DATA_DIR / "graph.json"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
TOP_K = 2          # direct vector matches
MAX_GRAPH_HOPS = 1 # how far to traverse from direct matches
MAX_EXPANDED = 3   # cap on graph-expanded nodes added to context
RELEVANCE_THRESHOLD = 0.35  # below this cosine similarity, treat the KB as "not relevant" to the query

# Muted but distinct palette — deep navy text on a warm off-white background
# so contrast stays clear regardless of the browser/OS theme.
COLOR_BG = "#f3f1ec"
COLOR_PANEL = "#ffffff"
COLOR_ACCENT = "#3d6b8a"        # deeper slate blue — direct matches
COLOR_ACCENT_SOFT = "#8fb3c9"   # lighter slate blue
COLOR_EXPANDED = "#b5824a"      # warm amber — graph-expanded neighbors
COLOR_INACTIVE = "#d8d5cd"      # pale grey — untouched nodes
COLOR_TEXT = "#1f2933"          # near-black navy, strong contrast
COLOR_MUTED_TEXT = "#52606d"
COLOR_BORDER = "#dedad2"
COLOR_HEADER_BG = "#22323f"     # deep navy banner behind the title

st.set_page_config(page_title="GraphRAG Study Assistant", page_icon="🕸️", layout="wide")

st.markdown(
    f"""
    <style>
    .stApp {{ background-color: {COLOR_BG}; }}
    section[data-testid="stSidebar"] {{ background-color: {COLOR_PANEL}; }}

    /* Force readable colors regardless of light/dark browser theme */
    h1, h2, h3, h4, p, span, label, .stMarkdown {{ color: {COLOR_TEXT} !important; }}
    [data-testid="stCaptionContainer"] {{ color: {COLOR_MUTED_TEXT} !important; }}

    .app-header {{
        background-color: {COLOR_HEADER_BG};
        border-radius: 12px;
        padding: 28px 32px;
        margin-bottom: 24px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.12);
    }}
    .app-header h1 {{ color: #ffffff !important; margin: 0 0 6px 0; font-size: 1.9rem; }}
    .app-header p {{ color: #c7d3db !important; margin: 0; font-size: 0.95rem; }}

    .chunk-card {{
        background-color: {COLOR_PANEL};
        border: 1px solid {COLOR_BORDER};
        border-radius: 10px;
        padding: 16px 18px;
        margin-bottom: 12px;
        box-shadow: 0 1px 4px rgba(0,0,0,0.05);
    }}
    .chunk-card.expanded {{ border-left: 4px solid {COLOR_EXPANDED}; }}
    .chunk-card.direct {{ border-left: 4px solid {COLOR_ACCENT}; }}
    .chunk-title {{ font-weight: 700; color: {COLOR_TEXT} !important; font-size: 1rem; margin-bottom: 4px; }}
    .chunk-tag {{
        display: inline-block;
        color: {COLOR_ACCENT} !important;
        background-color: {COLOR_ACCENT}18;
        border-radius: 20px;
        padding: 2px 10px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-bottom: 8px;
    }}
    .chunk-body {{ color: {COLOR_MUTED_TEXT} !important; font-size: 0.9rem; line-height: 1.5; }}

    .stTextInput input {{
        border-radius: 8px !important;
        border: 1.5px solid {COLOR_BORDER} !important;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Load data, build vector index + graph (cached)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading embedding model, building index and graph...")
def load_everything():
    with open(KB_PATH, "r") as f:
        docs = json.load(f)
    with open(GRAPH_PATH, "r") as f:
        graph_data = json.load(f)

    doc_by_id = {d["id"]: d for d in docs}

    model = SentenceTransformer(EMBED_MODEL_NAME)
    texts = [d["title"] + ". " + d["content"] for d in docs]
    embeddings = model.encode(texts, normalize_embeddings=True).astype("float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    G = nx.Graph()
    for d in docs:
        G.add_node(d["id"], title=d["title"])
    for e in graph_data["edges"]:
        G.add_edge(e["source"], e["target"], relation=e["relation"])

    return model, index, docs, doc_by_id, G


def vector_retrieve(query, model, index, docs, k=TOP_K):
    q_emb = model.encode([query], normalize_embeddings=True).astype("float32")
    scores, idxs = index.search(q_emb, k)
    results = []
    for score, idx in zip(scores[0], idxs[0]):
        if idx == -1:
            continue
        d = docs[idx]
        results.append({"id": d["id"], "title": d["title"], "content": d["content"], "score": float(score)})
    return results


def graph_expand(direct_ids, G, doc_by_id, max_new=MAX_EXPANDED):
    """1-hop traversal from direct matches, returning neighbor chunks + the
    relation/edge used to reach each one, so it's fully explainable."""
    expanded = []
    seen = set(direct_ids)
    for src_id in direct_ids:
        if src_id not in G:
            continue
        for neighbor_id in G.neighbors(src_id):
            if neighbor_id in seen:
                continue
            seen.add(neighbor_id)
            relation = G.edges[src_id, neighbor_id]["relation"]
            d = doc_by_id[neighbor_id]
            expanded.append({
                "id": neighbor_id,
                "title": d["title"],
                "content": d["content"],
                "via": doc_by_id[src_id]["title"],
                "relation": relation,
            })
            if len(expanded) >= max_new:
                return expanded
    return expanded


def generate_answer(query, direct_chunks, expanded_chunks, kb_relevant):
    context_parts = [f"[{c['title']}]\n{c['content']}" for c in direct_chunks]
    context_parts += [
        f"[{c['title']}] (connected via '{c['relation']}' to {c['via']})\n{c['content']}"
        for c in expanded_chunks
    ]
    context = "\n\n".join(context_parts)

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if api_key:
        try:
            import anthropic
            client = anthropic.Anthropic(api_key=api_key)
            if kb_relevant:
                prompt = (
                    "You are a helpful study assistant. Answer the question naturally "
                    "and conversationally, grounding your answer in the context below "
                    "where it applies. Some context was found via direct search, some "
                    "via a knowledge graph traversal from related concepts — you can "
                    "note when a graph connection adds useful nuance, but don't force "
                    "it if it's not relevant. If the context only partially covers the "
                    "question, fill the rest in from your own knowledge and say so.\n\n"
                    f"Context:\n{context}\n\nQuestion: {query}"
                )
            else:
                # Nothing in the knowledge base is actually relevant to this query —
                # don't force-feed unrelated ML passages into the prompt. Just answer
                # normally, like a regular Claude conversation.
                prompt = (
                    "Answer the question naturally and helpfully, as a normal "
                    "conversational assistant would. (Note: this question falls "
                    "outside the small ML-focused knowledge base this app is built "
                    f"around, so answer from your own general knowledge.)\n\n"
                    f"Question: {query}"
                )
            response = client.messages.create(
                model="claude-sonnet-5",
                max_tokens=700,
                messages=[{"role": "user", "content": prompt}],
            )
            return response.content[0].text
        except Exception as e:
            return f"(LLM call failed, showing extractive fallback: {e})\n\n" + extractive_fallback(direct_chunks, expanded_chunks)

    return extractive_fallback(direct_chunks, expanded_chunks)


def extractive_fallback(direct_chunks, expanded_chunks):
    if not direct_chunks:
        return "No relevant information found."
    top = direct_chunks[0]
    msg = f"**{top['title']}**: {top['content']}"
    if expanded_chunks:
        e = expanded_chunks[0]
        msg += f"\n\n**Related via graph ({e['relation']} → {e['via']})**: {e['title']} — {e['content']}"
    msg += "\n\n(No ANTHROPIC_API_KEY set — showing retrieved passages directly.)"
    return msg


def render_graph_html(G, doc_by_id, direct_ids, expanded_ids):
    net = Network(height="420px", width="100%", bgcolor=COLOR_PANEL, font_color=COLOR_TEXT)
    net.toggle_physics(True)

    for node_id in G.nodes():
        title = doc_by_id[node_id]["title"]
        if node_id in direct_ids:
            color, size = COLOR_ACCENT, 26
        elif node_id in expanded_ids:
            color, size = COLOR_EXPANDED, 20
        else:
            color, size = COLOR_INACTIVE, 14
        net.add_node(node_id, label=title, color=color, size=size,
                     font={"size": 13, "color": COLOR_TEXT})

    for u, v, data in G.edges(data=True):
        active = (u in direct_ids or u in expanded_ids) and (v in direct_ids or v in expanded_ids)
        edge_color = COLOR_ACCENT_SOFT if active else COLOR_BORDER
        net.add_edge(u, v, label=data.get("relation", ""), color=edge_color,
                     font={"size": 9, "color": COLOR_MUTED_TEXT})

    net.set_options("""
    { "physics": { "stabilization": true, "barnesHut": { "gravitationalConstant": -3000 } },
      "edges": { "smooth": false } }
    """)
    return net.generate_html()


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="app-header">
        <h1>🕸️ GraphRAG Study Assistant</h1>
        <p>Retrieves by vector similarity, then expands via a concept graph to pull in
        related topics pure text-matching would miss — with the reasoning visualized.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

model, index, docs, doc_by_id, G = load_everything()

with st.sidebar:
    st.subheader("Knowledge graph")
    st.write(f"{G.number_of_nodes()} concepts, {G.number_of_edges()} relationships")
    for d in docs:
        st.markdown(f"- {d['title']}")
    st.divider()
    st.caption(
        "Set `ANTHROPIC_API_KEY` as an environment variable for fully generated "
        "answers. Without it, the app shows retrieved passages directly."
    )

query = st.text_input("Ask a question", placeholder="e.g. How do I stop my model from overfitting?")

if query:
    direct = vector_retrieve(query, model, index, docs, k=TOP_K)
    kb_relevant = bool(direct) and direct[0]["score"] >= RELEVANCE_THRESHOLD
    direct_ids = [d["id"] for d in direct]
    expanded = graph_expand(direct_ids, G, doc_by_id, max_new=MAX_EXPANDED) if kb_relevant else []
    expanded_ids = [e["id"] for e in expanded]

    col1, col2 = st.columns([1.2, 1])

    with col1:
        st.subheader("Answer")
        with st.spinner("Retrieving, traversing graph, and generating..."):
            answer = generate_answer(query, direct if kb_relevant else [], expanded, kb_relevant)
        st.markdown(answer)

        if kb_relevant:
            st.subheader("Direct matches")
            for r in direct:
                st.markdown(
                    f"""<div class="chunk-card direct">
                        <div class="chunk-title">{r['title']}</div>
                        <div class="chunk-tag">similarity: {r['score']:.3f}</div>
                        <div class="chunk-body">{r['content']}</div>
                    </div>""",
                    unsafe_allow_html=True,
                )

            if expanded:
                st.subheader("Pulled in via the graph")
                for e in expanded:
                    st.markdown(
                        f"""<div class="chunk-card expanded">
                            <div class="chunk-title">{e['title']}</div>
                            <div class="chunk-tag">{e['relation']} → {e['via']}</div>
                            <div class="chunk-body">{e['content']}</div>
                        </div>""",
                        unsafe_allow_html=True,
                    )
        else:
            st.caption(
                "No strong match in the knowledge base for this question — "
                "answered from general knowledge instead."
            )

    with col2:
        st.subheader("Concept graph")
        html = render_graph_html(G, doc_by_id, set(direct_ids), set(expanded_ids))
        components.html(html, height=440, scrolling=False)
        st.caption(
            "Slate blue = direct vector matches. Tan = pulled in through a graph "
            "connection. Grey = not used for this answer."
        )

        if direct:
            st.subheader("Similarity scores")
            titles = [r["title"] for r in direct][::-1]
            scores = [r["score"] for r in direct][::-1]
            fig = go.Figure(go.Bar(
                x=scores, y=titles, orientation="h",
                marker=dict(color=COLOR_ACCENT, line=dict(color=COLOR_ACCENT_SOFT, width=1)),
                text=[f"{s:.3f}" for s in scores], textposition="outside",
            ))
            fig.update_layout(
                plot_bgcolor=COLOR_PANEL, paper_bgcolor=COLOR_PANEL,
                font=dict(color=COLOR_TEXT, size=12),
                xaxis=dict(title="cosine similarity", range=[0, 1], gridcolor=COLOR_BORDER),
                yaxis=dict(title=None),
                margin=dict(l=10, r=10, t=10, b=10), height=220,
            )
            st.plotly_chart(fig, use_container_width=True)
else:
    st.info("Type a question above to see vector retrieval + graph traversal in action.")
