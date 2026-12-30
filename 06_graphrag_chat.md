# Μάθημα 6: Διαδραστικό GraphRAG Chat (`06_graphrag_chat.py`)

## Σκοπός

Ολοκληρωμένη εφαρμογή συνομιλίας GraphRAG στο τερματικό (CLI), που συνδέει την ανάκτηση του Μαθήματος 5 με το Gemini API για τεκμηριωμένες απαντήσεις, μνήμη διαλόγου και πλήρη επεξηγησιμότητα (πηγές και μονοπάτια γράφου).

## Τι υλοποιεί

- **Modes ανάκτησης:** `auto` (Auto-Router μεταξύ `local` και `global`), `local`, `global` και `vector`.
- **Σύνθεση δομημένου context (Augmentation):**
  - `local`: `[Οντότητες Γράφου]` + `[Σχέσεις / Triples Γράφου]` + `[Αποσπάσματα Εγγράφων]`.
  - `global`: `[Περιλήψεις Κοινοτήτων (Community Reports)]`.
  - `vector`: `[Αποσπάσματα Εγγράφων (Vector RAG)]`.
- **Παραγωγή απάντησης:** `gemini-2.5-flash` (με retry και fallback στο `gemini-2.5-flash-lite`, `temperature=0.2`, `v1beta`) με αυστηρές οδηγίες γείωσης (`SYSTEM_INSTRUCTION`).
- **Μνήμη συνομιλίας:** Κρατάει τους τελευταίους `MAX_HISTORY_TURNS = 4` γύρους για follow-up ερωτήσεις.
- **Επεξηγησιμότητα:** Εμφανίζει κάτω από κάθε απάντηση τα `triples` (`source --[relation]--> target`) και τις πηγές (αρχεία PDF & σελίδες ή κοινότητες `C0X`).

## Είσοδος & Έξοδος

- **Είσοδος:** `graph_data/knowledge_graph.graphml`, συλλογές ChromaDB και ερώτηση χρήστη.
- **Έξοδος:** Απάντηση, μονοπάτια γράφου και πηγές στο τερματικό.

## Εκτέλεση & Εντολές

```powershell
# Διαδραστική συνομιλία (mode=auto)
python 06_graphrag_chat.py

# Μονή ερώτηση με επιλεγμένο mode
python 06_graphrag_chat.py "Πώς συνδέεται το πηνίο με το ρεύμα;" --mode local
python 06_graphrag_chat.py "Δώσε μια σύνοψη όλων των εγγράφων." --mode global
```

Εντολές μέσα στη διαδραστική λειτουργία:

- `mode auto | local | global | vector` — αλλαγή μεθόδου ανάκτησης.
- `hops 1 | 2` — βάθος διάσχισης γράφου στο Local Search.
- `clear` — καθαρισμός ιστορικού συνομιλίας.
- `exit` / `quit` / `q` — έξοδος.
