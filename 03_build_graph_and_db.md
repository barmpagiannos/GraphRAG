# Μάθημα 3: Entity Resolution, Γράφος Γνώσης & ChromaDB (`03_build_graph_and_db.py`)

## Σκοπός

Μετατροπή των ακατέργαστων εξαγωγών του Μαθήματος 2 σε έναν ενιαίο, καθαρό **Knowledge Graph** (`NetworkX`), παραγωγή διαδραστικής οπτικοποίησης (`PyVis`) και δημιουργία των διανυσματικών συλλογών στη **ChromaDB**.

## Τι υλοποιεί

### Βήμα 1: Entity Resolution & NetworkX DiGraph

- Κανονικοποιεί τα ονόματα οντοτήτων με `normalize_key()`: πεζά, αφαίρεση τόνων (Unicode NFD), καθαρισμός στίξης και εφαρμογή πίνακα συνωνύμων (`ALIASES`, π.χ. `ΤΝ` / `AI` / `Artificial Intelligence`).
- Συγχωνεύει διπλότυπες οντότητες και παράλληλες ακμές (`merge_descriptions`, μέσο `weight`, `evidence_count`, `mentions`, `chunk_ids`, `sources`).
- Κατασκευάζει κατευθυνόμενο γράφο (`nx.DiGraph`) και εκτυπώνει τους top-10 πιο συνδεδεμένους κόμβους (hubs).
- Αποθηκεύει τον γράφο σε `GraphML` (συμβατούς απλούς τύπους) και σε `JSON` (πλήρεις λίστες).

### Βήμα 2: Διαδραστική Οπτικοποίηση (PyVis)

- Εξάγει το αυτόνομο `graph_data/graph.html` με:
  - `cdn_resources="in_line"` και `select_menu=False` (χωρίς εξάρτηση από εξωτερικό φάκελο `lib/`).
  - Ρητή εγγραφή `encoding="utf-8"` (αποφυγή σφάλματος `cp1253` στα Windows).
  - Χρωματική κωδικοποίηση ανά τύπο οντότητας (`TYPE_COLORS`), μέγεθος κόμβου ανάλογο του `degree`, tooltips και κουμπιά πλοήγησης.

### Βήμα 3: Vector DB στη ChromaDB (`gemini-embedding-001`)

- Δημιουργεί δύο συλλογές cosine similarity με checkpointing στον φάκελο `chroma_db/`:
  - `graphrag_chunks`: τα chunks κειμένου των PDF.
  - `graphrag_entities`: οι οντότητες του γράφου (`name (type): description`), για την εύρεση seed nodes στο Local Search.

## Είσοδος & Έξοδος

- **Είσοδος:** `graph_data/chunks.json`, `graph_data/extractions.json`.
- **Έξοδος:**
  - `graph_data/knowledge_graph.graphml`
  - `graph_data/knowledge_graph.json`
  - `graph_data/graph.html`
  - Συλλογές ChromaDB: `graphrag_chunks`, `graphrag_entities`.

## Εκτέλεση & Επιλογές (CLI)

```powershell
# Μόνο γράφος και graph.html (0 κλήσεις API)
python 03_build_graph_and_db.py --graph-only

# Πλήρης κατασκευή: γράφος + embeddings ChromaDB
python 03_build_graph_and_db.py

# Καθαρό ξαναχτίσιμο συλλογών ChromaDB
python 03_build_graph_and_db.py --reset-db
```
