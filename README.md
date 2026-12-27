# GraphRAG Study Assistant

An AI-powered study assistant that combines **Retrieval-Augmented Generation (RAG)** with **Knowledge Graphs** to provide context-aware answers to user queries. It integrates semantic vector search and graph-based retrieval to discover relevant information beyond traditional similarity search.

## 🚀 Features

- **Semantic Search:** Uses Sentence Transformers to generate text embeddings and FAISS for efficient similarity-based retrieval.
- **Knowledge Graph Retrieval:** Uses NetworkX to explore relationships between concepts and retrieve additional relevant information through one-hop graph traversal.
- **AI-Powered Answers:** Integrates Claude API to generate context-aware responses using retrieved information.
- **Fallback Answer Generation:** Provides extractive answers when the Claude API is not configured.
- **Interactive Knowledge Graph:** Visualizes relationships between concepts using PyVis.
- **Retrieval Visualization:** Displays retrieval scores and relevant information using Plotly.
- **Interactive Interface:** Built with Streamlit for an easy-to-use study experience.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core development |
| Streamlit | User interface |
| Sentence Transformers | Text embeddings |
| FAISS | Vector similarity search |
| NetworkX | Knowledge graph traversal |
| Claude API | Answer generation |
| PyVis | Knowledge graph visualization |
| Plotly | Retrieval score visualization |
| NumPy | Numerical operations |

## 🏗️ System Architecture

1. **User Query:** The user submits a question through the Streamlit interface.
2. **Embedding Generation:** Sentence Transformers converts the query into a vector representation.
3. **Vector Retrieval:** FAISS retrieves the most relevant knowledge-base passages.
4. **Graph Expansion:** NetworkX performs one-hop traversal to discover related concepts.
5. **Context Generation:** Retrieved passages and graph-expanded information are combined.
6. **Answer Generation:** Claude API generates a context-aware answer, with an extractive fallback if the API is unavailable.
7. **Visualization:** Relevant passages, knowledge graph connections, and retrieval scores are displayed.

## 📂 Project Structure

```text
GraphRAG-Study-Assistant/
│
├── app.py
├── data/
│   ├── knowledge_base.json
│   └── graph.json
│
├── .streamlit/
│   └── config.toml
│
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Harshdeepk123/GraphRAG-Study-Assistant.git
cd GraphRAG-Study-Assistant
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Claude API (Optional)

Create a `.env` file in the project directory and add:

```env
ANTHROPIC_API_KEY=your_api_key_here
```

Without an API key, the application uses its extractive fallback mechanism.

### 5. Run the application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal to access the application.

## 📚 Knowledge Base

The project uses two JSON files:

- `knowledge_base.json`: Stores concepts and their associated educational content.
- `graph.json`: Stores relationships between concepts using labeled edges.

The knowledge base and graph can be customized to support different subjects and learning materials.

## 🔮 Future Enhancements

- Automatic knowledge graph construction from uploaded documents.
- Multi-hop graph traversal for deeper contextual retrieval.
- Support for PDF and document-based knowledge extraction.
- Improved retrieval ranking by combining vector similarity and graph relationships.
- Integration with larger knowledge graphs and graph databases.

## 👨‍💻 Author

**Harshdeep Kaur**

[GitHub](https://github.com/Harshdeepk123) | [LinkedIn](https://www.linkedin.com/in/harshdeep-kaur06/)

---

⭐ If you find this project interesting, consider giving the repository a star!
