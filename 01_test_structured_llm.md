# Μάθημα 1: Δομημένη Εξαγωγή με Gemini & Pydantic (`01_test_structured_llm.py`)

## Σκοπός

Επαλήθευση της σύνδεσης με το Gemini API και επίδειξη **Structured Output** (αυστηρά δομημένης απάντησης JSON) με τη χρήση **Pydantic**. Αποτελεί το θεμέλιο του GraphRAG, καθώς μετατρέπει ελεύθερο κείμενο σε οντότητες (κόμβους) και σχέσεις (ακμές).

## Τι υλοποιεί

- Φορτώνει το `GEMINI_API_KEY` από το αρχείο `.env`.
- Ορίζει τα Pydantic schemas:
  - `Entity`: `name`, `type`, `description`.
  - `Relationship`: `source`, `relation`, `target`, `description`, `weight` (0.0 έως 10.0).
  - `GraphExtraction`: λίστες `entities` και `relationships`.
- Καλεί το μοντέλο `gemini-2.5-flash` (ρυθμίζεται από τη σταθερά `MODEL_NAME`) με:
  - `response_mime_type="application/json"`
  - `response_schema=GraphExtraction`
  - `temperature=0.0`
- Εκτυπώνει αναγνώσιμα τις εξαγόμενες οντότητες, τις σχέσεις με βάρος (`weight`) και το τελικό JSON.

## Είσοδος & Έξοδος

- **Είσοδος:** Ενσωματωμένο δοκιμαστικό κείμενο (`SAMPLE_TEXT`) στα Ελληνικά.
- **Έξοδος:** Εμφάνιση στο τερματικό (δεν δημιουργεί αρχεία στον δίσκο).

## Εκτέλεση

```powershell
python 01_test_structured_llm.py
```

## Κύριες Ρυθμίσεις

- `MODEL_NAME`: `"gemini-2.5-flash"` (εναλλακτικά `"gemini-2.5-flash-lite"`).
- `SYSTEM_INSTRUCTION`: οδηγίες κανονικοποίησης ονομάτων, ελληνικών περιγραφών και αποφυγής επινοήσεων.
