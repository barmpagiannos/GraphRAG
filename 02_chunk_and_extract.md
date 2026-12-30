# Μάθημα 2: Ανάγνωση PDF, Υβριδικό Chunking & Batched Εξαγωγή (`02_chunk_and_extract.py`)

## Σκοπός

Μετατροπή όλων των αρχείων PDF του φακέλου `documents/` σε καθαρά, δομημένα chunks με `pymupdf4llm` και εξαγωγή οντοτήτων και σχέσεων ανά chunk με ελάχιστες κλήσεις API (batching + fallback + cache).

## Τι υλοποιεί

### Βήμα 1: Υβριδικό Chunking (#2 Structure-aware + #1 Fallback)

- Μετατρέπει κάθε PDF σε Markdown ανά σελίδα με `pymupdf4llm.to_markdown(..., page_chunks=True)`.
- Καθαρίζει περιττές ετικέτες εικόνων και HTML comments (`clean_markdown`).
- Χωρίζει τη σελίδα σε λογικά blocks (`heading`, `table`, `paragraph`) διατηρώντας ακέραιους τους πίνακες Markdown (`split_large_table` επαναλαμβάνει τις κεφαλίδες αν ένας πίνακας είναι πολύ μεγάλος).
- Σπάει μόνο υπερμεγέθεις παραγράφους σε όρια προτάσεων με επικάλυψη (`split_long_paragraph`, `CHUNK_SIZE = 1000`, `CHUNK_OVERLAP = 150`).
- Δημιουργεί σταθερό `chunk_hash` (SHA-256) για αξιόπιστο caching.

### Βήμα 2: Batched Εξαγωγή με Retry, Fallback & Cache

- Ομαδοποιεί τα μη-cached chunks σε πακέτα (`BATCH_SIZE = 6`) χρησιμοποιώντας τα schemas `ChunkExtraction` και `BatchGraphExtraction`.
- Καλεί το Gemini μέσω `v1beta` (`http_options=types.HttpOptions(api_version="v1beta")`, απαραίτητο για `system_instruction`).
- Χρησιμοποιεί κύριο μοντέλο `gemini-2.5-flash-lite` (έως 2 retries σε `429/500/503/504`) με αυτόματο fallback στο `gemini-2.5-flash`.
- Αν το batch παραλείψει κάποιο `chunk_id`, το ζητάει αυτόματα με μεμονωμένη κλήση.
- Αποθηκεύει την πρόοδο μετά από κάθε batch στο `graph_data/extractions_cache.json`.

## Είσοδος & Έξοδος

- **Είσοδος:** Αρχεία `.pdf` στον φάκελο `documents/`.
- **Έξοδος:**
  - `graph_data/chunks.json`
  - `graph_data/extractions_cache.json`
  - `graph_data/extractions.json`

## Εκτέλεση & Επιλογές (CLI)

```powershell
# Μόνο chunking (0 κλήσεις API)
python 02_chunk_and_extract.py --chunk-only

# Δοκιμή στα πρώτα 6 chunks
python 02_chunk_and_extract.py --limit 6

# Πλήρης batched εξαγωγή με cache
python 02_chunk_and_extract.py

# Άλλα διαθέσιμα flags
python 02_chunk_and_extract.py --file "electric circuits.pdf" --batch-size 6
python 02_chunk_and_extract.py --force
```
