# Μάθημα 5: Ανάκτηση — Vector RAG vs Local vs Global (`05_graph_retrieve.py`)

## Σκοπός

Δοκιμή και σύγκριση των μηχανών ανάκτησης πριν από την παραγωγή απάντησης από το LLM, ώστε να φαίνεται καθαρά τι προσθέτει ο γράφος γνώσης σε σχέση με την κλασική Vector RAG.

## Τι υλοποιεί

Κωδικοποιεί την ερώτηση με `gemini-embedding-001` και `task_type="RETRIEVAL_QUERY"` (ασύμμετρη αναζήτηση) και υποστηρίζει:

- **Vector RAG (`vector`):** Ανακτά τα top-K πιο όμοια chunks απευθείας από το `graphrag_chunks`.
- **GraphRAG Local Search (`local`):**
  1. Βρίσκει τις πιο σχετικές seed οντότητες στο `graphrag_entities`.
  2. Διασχίζει τον γράφο NetworkX (1-hop ή 2-hop με `--hops`, εισερχόμενες & εξερχόμενες ακμές).
  3. Συλλέγει τις σημαντικότερες σχέσεις (`triples`) και βαθμολογεί/ανακτά τα πρωτότυπα chunks (`graph_votes`).
- **GraphRAG Global Search (`global`):** Αναζητά τα πιο σχετικά Community Reports στο `graphrag_communities`.
- **Auto-Router (`auto`):** Pydantic schema `RouteDecision` μέσω `gemini-2.5-flash-lite` (fallback `gemini-2.5-flash`) που προτείνει `local` ή `global` με σύντομη αιτιολόγηση.
- **Compare (`compare`, προεπιλογή):** Εμφανίζει και τις τρεις μεθόδους δίπλα-δίπλα για την ίδια ερώτηση.

## Είσοδος & Έξοδος

- **Είσοδος:** `graph_data/knowledge_graph.graphml` και συλλογές ChromaDB (`graphrag_chunks`, `graphrag_entities`, `graphrag_communities`).
- **Έξοδος:** Αποτελέσματα ανάκτησης στο τερματικό (οντότητες, triples, chunks, κοινότητες και scores).

## Εκτέλεση & Επιλογές (CLI)

```powershell
# Σύγκριση και των 3 μεθόδων σε μία ερώτηση
python 05_graph_retrieve.py "Πώς συνδέεται ο πυκνωτής με την τάση και το ρεύμα;"

# Ερώτηση σε συγκεκριμένο mode
python 05_graph_retrieve.py "Ποια είναι τα κύρια θέματα όλων των εγγράφων;" --mode global
python 05_graph_retrieve.py "Τι είναι η αυτεπαγωγή;" --mode local --hops 2 --top-k 5

# Διαδραστική λειτουργία (εντολές: mode compare|vector|local|global|auto, exit)
python 05_graph_retrieve.py
```
