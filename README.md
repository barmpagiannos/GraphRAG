# GraphRAG σε Python

Πρακτική σειρά μαθημάτων για την κατασκευή συστήματος **GraphRAG (Graph Retrieval-Augmented Generation)** σε Python, αξιοποιώντας:

- **Gemini API (`google-genai`)** για δομημένη εξαγωγή οντοτήτων/σχέσεων, περιλήψεις κοινοτήτων, embeddings (`gemini-embedding-001`) και παραγωγή απαντήσεων.
- **pymupdf4llm** για μετατροπή PDF σε δομημένο Markdown.
- **NetworkX** και **PyVis** για τοπικό γράφο γνώσης, εντοπισμό κοινοτήτων (Louvain) και διαδραστική οπτικοποίηση.
- **ChromaDB** για αποθήκευση embeddings (chunks, οντότητες και περιλήψεις κοινοτήτων).
- **Streamlit** για τοπικό web περιβάλλον συνομιλίας και εξερεύνησης του γράφου.

Πλήρης θεωρητική τεκμηρίωση υπάρχει και στο [GraphRAG.docx](GraphRAG.docx).

---

## Περιεχόμενα

| # | Ενότητα | Ετικέτα / Εκφώνηση | Κώδικας |
| :-: | :--- | :--- | :--- |
| 01 | **1:** Δομημένη Εξαγωγή με Gemini & Pydantic | [01_test_structured_llm.md](01_test_structured_llm.md) | [01_test_structured_llm.py](01_test_structured_llm.py) |
| 02 | **2:** Ανάγνωση PDF, Υβριδικό Chunking & Batched Εξαγωγή | [02_chunk_and_extract.md](02_chunk_and_extract.md) | [02_chunk_and_extract.py](02_chunk_and_extract.py) |
| 03 | **3:** Entity Resolution, Γράφος Γνώσης (NetworkX/PyVis) & ChromaDB | [03_build_graph_and_db.md](03_build_graph_and_db.md) | [03_build_graph_and_db.py](03_build_graph_and_db.py) |
| 04 | **4:** Εντοπισμός Κοινοτήτων (Louvain) & Community Reports | [04_communities_and_summaries.md](04_communities_and_summaries.md) | [04_communities_and_summaries.py](04_communities_and_summaries.py) |
| 05 | **5:** Ανάκτηση: Vector RAG vs Local Search vs Global Search | [05_graph_retrieve.md](05_graph_retrieve.md) | [05_graph_retrieve.py](05_graph_retrieve.py) |
| 06 | **6:** Διαδραστικό GraphRAG Chat (CLI) με Πηγές & Triples | [06_graphrag_chat.md](06_graphrag_chat.md) | [06_graphrag_chat.py](06_graphrag_chat.py) |
| 07 | **7:** Web Εφαρμογή GraphRAG (Streamlit UI & 3-way Σύγκριση) | [07_graphrag_app.md](07_graphrag_app.md) | [07_graphrag_app.py](07_graphrag_app.py) |
| -- | **Module:** Κοινή Μηχανή GraphRAG | [graphrag_engine.md](graphrag_engine.md) | [graphrag_engine.py](graphrag_engine.py) |

---

## Δομή Φακέλου

```text
GraphRAG/
├── documents/                        # Αρχεία PDF εισόδου
├── chroma_db/                        # Τοπική βάση ChromaDB (δημιουργείται αυτόματα)
├── graph_data/                       # chunks, extractions, GraphML, communities, graph.html
├── venv/                             # Εικονικό περιβάλλον Python
├── .env                              # GEMINI_API_KEY (δεν ανεβαίνει στο git)
├── .gitignore                        # Εξαιρέσεις για git (εξαιρεί venv, .env, caches, κ.λπ.)
├── requirements.txt                  # Εξαρτήσεις Python
├── GraphRAG.docx                     # Συγκεντρωτικές σημειώσεις / εγχειρίδιο
├── 01_test_structured_llm.py / .md
├── 02_chunk_and_extract.py / .md
├── 03_build_graph_and_db.py / .md
├── 04_communities_and_summaries.py / .md
├── 05_graph_retrieve.py / .md
├── 06_graphrag_chat.py / .md
├── 07_graphrag_app.py / .md
└── graphrag_engine.py / .md
```

---

## Εγκατάσταση & Εκτέλεση

1. Δημιουργία και ενεργοποίηση εικονικού περιβάλλοντος:

```powershell
cd "C:\Users\Βασίλης\Desktop\Python\GraphRAG"
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Ρύθμιση API key στο αρχείο `.env`:

```text
GEMINI_API_KEY=το_δικό_σου_api_key
```

3. Σειρά εκτέλεσης των μαθημάτων:

```powershell
python 01_test_structured_llm.py
python 02_chunk_and_extract.py
python 03_build_graph_and_db.py
python 04_communities_and_summaries.py
python 05_graph_retrieve.py
python 06_graphrag_chat.py
streamlit run 07_graphrag_app.py
```
