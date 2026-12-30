# Κοινή Μηχανή GraphRAG (`graphrag_engine.py`)

## Σκοπός

Επαναχρησιμοποιήσιμο module που συγκεντρώνει όλη τη βασική λογική του GraphRAG (φόρτωση πόρων, κλήσεις Gemini, μηχανές ανάκτησης και οπτικοποίηση PyVis), διαχωρίζοντας τη λογική από το UI (`07_graphrag_app.py`). Αντίστοιχο του `rag_engine.py` στο project `RAG/`.

## Κύριες Συναρτήσεις

### Φόρτωση πόρων & στατιστικά

- `get_genai_client()`: αρχικοποιεί τον `genai.Client` με `GEMINI_API_KEY` και `api_version="v1beta"`.
- `get_chroma_client()`: συνδέεται στην τοπική `chroma_db/`.
- `load_graph()`: φορτώνει το `graph_data/knowledge_graph.graphml` ως `nx.DiGraph`.
- `load_communities()`: φορτώνει το `graph_data/communities.json`.
- `list_documents()`: επιστρέφει τα PDF του φακέλου `documents/`.
- `get_system_stats(G, chroma_client)`: συγκεντρώνει πλήθος PDF, κόμβων, ακμών, chunks, οντοτήτων και κοινοτήτων.

### Κλήσεις Gemini

- `embed_query(client, query)`: embedding ερώτησης (`gemini-embedding-001`, `task_type="RETRIEVAL_QUERY"`) με retry.
- `route_query(client, query)`: Auto-Router (`RouteDecision`) μεταξύ `local` και `global` (`gemini-2.5-flash-lite` με fallback `gemini-2.5-flash`).
- `generate_answer(client, prompt)`: παραγωγή τελικής απάντησης (`gemini-2.5-flash` με fallback `gemini-2.5-flash-lite`).

### Ανάκτηση & Ερώτηση

- `vector_retrieve(...)`: ανάκτηση top-K chunks από `graphrag_chunks`.
- `local_retrieve(...)`: seed entities -> 1/2-hop traversal -> triples -> chunks με `graph_votes`. Επιστρέφει επιπλέον `highlighted_ids` και `context_ids`.
- `global_retrieve(...)`: ανάκτηση Community Reports από `graphrag_communities`.
- `ask_graphrag(...)`: ενορχηστρώνει router, ανάκτηση, σύνθεση prompt (με μνήμη έως `MAX_HISTORY_TURNS = 4`) και παραγωγή απάντησης, επιστρέφοντας ενιαίο dict για το UI.

### Οπτικοποίηση

- `render_pyvis_html(G, highlighted_ids, context_ids, full_graph, height_px)`: παράγει αυτόνομο inline UTF-8 HTML γράφο (`PyVis`). Φωτίζει με χρυσό (`#FBBF24`) τους κόμβους και τις γειτονικές ακμές που χρησιμοποιήθηκαν στην τελευταία απάντηση.

## Χρήση

Δεν εκτελείται απευθείας — εισάγεται από το `07_graphrag_app.py`:

```python
import graphrag_engine as eng
```
