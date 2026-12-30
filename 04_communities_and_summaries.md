# Μάθημα 4: Εντοπισμός Κοινοτήτων & Community Reports (`04_communities_and_summaries.py`)

## Σκοπός

Υλοποίηση του βασικού μηχανισμού του GraphRAG για **Global Search**: ομαδοποίηση συνδεδεμένων κόμβων σε θεματικές κοινότητες, δημιουργία περιλήψεων (Community Reports) από το Gemini και αποθήκευση των embeddings τους στη ChromaDB.

## Τι υλοποιεί

### Βήμα 1: Εντοπισμός Κοινοτήτων (Louvain)

- Φορτώνει το `graph_data/knowledge_graph.graphml`, το μετατρέπει σε μη κατευθυνόμενο γράφο και τρέχει `nx.community.louvain_communities(..., weight="weight", resolution=1.0, seed=42)`.
- Κρατάει τις κοινότητες με τουλάχιστον `MIN_COMMUNITY_SIZE = 4` κόμβους, ταξινομημένες κατά μέγεθος (`C01`, `C02`, ...).
- Για κάθε κοινότητα συλλέγει τις κορυφαίες οντότητες (βάσει degree), τις ισχυρότερες εσωτερικές ακμές και τις πηγές PDF.

### Βήμα 2: Community Reports (Batched + Fallback + Cache)

- Ομαδοποιεί τις κοινότητες σε πακέτα (`SUMMARY_BATCH_SIZE = 4`).
- Χρησιμοποιεί `gemini-2.5-flash-lite` (fallback `gemini-2.5-flash`, `v1beta`) με Pydantic schema `BatchCommunityReports` / `CommunityReport`:
  - `community_id`, `title`, `summary`, `key_findings` (3–5 σημεία), `rating` (1.0–10.0).
- Χρησιμοποιεί `fingerprint` (SHA-256 των ταξινομημένων `node_ids`) για caching στο `graph_data/communities_cache.json`.

### Βήμα 3: Embeddings Περιλήψεων στη ChromaDB

- Κωδικοποιεί κάθε αναφορά κοινότητας με `gemini-embedding-001` (`task_type="RETRIEVAL_DOCUMENT"`).
- Τις αποθηκεύει στη συλλογή `graphrag_communities` (cosine similarity).

## Είσοδος & Έξοδος

- **Είσοδος:** `graph_data/knowledge_graph.graphml`.
- **Έξοδος:**
  - `graph_data/communities_cache.json`
  - `graph_data/communities.json`
  - Συλλογή ChromaDB: `graphrag_communities`.

## Εκτέλεση & Επιλογές (CLI)

```powershell
# Μόνο εντοπισμός κοινοτήτων (0 κλήσεις API)
python 04_communities_and_summaries.py --detect-only

# Πλήρης εκτέλεση: Louvain + περιλήψεις LLM + ChromaDB
python 04_communities_and_summaries.py

# Άλλα διαθέσιμα flags
python 04_communities_and_summaries.py --min-size 5
python 04_communities_and_summaries.py --force --reset-db
```
