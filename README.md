# GraphRAG Study Assistant

A retrieval-augmented generation system that combines **vector similarity
search** with **knowledge graph traversal** — going beyond plain RAG, which
only ever finds passages that are textually/semantically close to the query.

## Why GraphRAG instead of plain RAG

Plain RAG misses relevant content when the wording doesn't overlap. Example:
ask *"How do I stop my model from overfitting?"* — plain vector search might
miss "Data Augmentation" if the query doesn't closely match that passage's
wording. GraphRAG catches it anyway, because the knowledge graph has an
explicit `addressed by` edge from "Overfitting vs Underfitting" to
"Data Augmentation" — so it gets pulled in via graph traversal even though
vector similarity alone wouldn't rank it highly.

This mirrors real GraphRAG systems (e.g. Microsoft's GraphRAG research),
just at a scale you can build, run, and fully explain in an interview.

## Architecture

```
User question
     │
     ▼
Embed query (all-MiniLM-L6-v2) ──► FAISS vector search ──► top-K direct matches
     │                                                            │
     │                                                            ▼
     │                                          1-hop traversal over concept graph
     │                                          (networkx) from each direct match
     │                                                            │
     └──────────────────────► combined context ◄──────────────────┘
                                      │
                                      ▼
                     Claude API (if key set) or extractive fallback
                                      │
                                      ▼
        Streamlit UI: answer + passage cards + interactive graph + score chart
```

The graph itself (`data/graph.json`) encodes relationships between concepts
— e.g. "Regularization Techniques" `addressed by` "Overfitting vs
Underfitting", "Transformer Architecture" `built on` "Attention Mechanism".
Each edge has a labeled relation type, which is shown to the user so every
graph-expanded result is explainable, not a black box.

## Setup

```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

pip install -r requirements.txt

# optional — enables fully generated answers instead of extractive fallback
cp .env.example .env
# edit .env and add ANTHROPIC_API_KEY, then:
export ANTHROPIC_API_KEY=your_key_here

streamlit run app.py
```

First run downloads the `all-MiniLM-L6-v2` embedding model (~80MB) once.

## Making it your own

Two files define everything:
- `data/knowledge_base.json` — the passages (id, title, content)
- `data/graph.json` — the relationships between them (source, target, relation)

Swap both for a domain you know — course material, a hobby, product docs —
and the retrieval + graph traversal logic works unchanged. For a bigger
upgrade, you could auto-generate the graph edges with an LLM prompted to
extract relationships from your documents instead of hand-writing them.

## Interview talking points

- **Why graph traversal on top of vector search**: catches conceptually
  related content that doesn't share vocabulary with the query — a known
  limitation of pure embedding similarity.
- **Why the graph is hand-authored here**: for a small, clean demo it keeps
  relationships accurate and explainable. At scale, you'd extract entities/
  relations automatically (e.g. an LLM extraction pass, or an NER pipeline)
  — worth mentioning as a natural extension.
- **Why relations are labeled, not just edges**: makes every graph-expanded
  result auditable — you can always answer "why was this included?"
- **Extensions to mention**: automatic graph construction from raw documents,
  multi-hop traversal with decay weighting, combining graph centrality with
  similarity score for ranking, swapping networkx for Neo4j at scale.

## Project structure

```
graphrag_project/
├── app.py                   # Retrieval + graph traversal + generation + UI
├── data/
│   ├── knowledge_base.json  # Passages
│   └── graph.json           # Concept relationships
├── requirements.txt
├── .env.example
└── README.md
```
