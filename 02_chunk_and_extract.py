import argparse
import hashlib
import json
import os
import random
import re
import time
from pathlib import Path

import pymupdf4llm
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field

# =============================================================================
# ΡΥΘΜΙΣΕΙΣ (CONFIG)
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent
DOCUMENTS_DIR = BASE_DIR / "documents"
GRAPH_DATA_DIR = BASE_DIR / "graph_data"

CHUNKS_FILE = GRAPH_DATA_DIR / "chunks.json"
EXTRACTIONS_CACHE_FILE = GRAPH_DATA_DIR / "extractions_cache.json"
EXTRACTIONS_FILE = GRAPH_DATA_DIR / "extractions.json"

PRIMARY_MODEL = "gemini-2.5-flash-lite"
FALLBACK_MODELS = ["gemini-2.5-flash-lite", "gemini-2.5-flash"]
BATCH_SIZE = 6
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
MIN_CHUNK_CHARS = 80
API_PACING_SECONDS = 0.8

SYSTEM_INSTRUCTION = """Είσαι ειδικός στην κατασκευή Knowledge Graphs (Γράφων Γνώσης) για GraphRAG.
Θα λάβεις μια ομάδα (batch) από αποσπάσματα εγγράφων, καθένα με το δικό του μοναδικό `chunk_id`.
Για ΚΑΘΕ απόσπασμα ξεχωριστά, εξήγαγε:
1. Όλες τις σημαντικές οντότητες (entities) με καθαρό, κανονικοποιημένο όνομα, τύπο και σύντομη περιγραφή.
2. Όλες τις ξεκάθαρες σχέσεις (relationships) μεταξύ των οντοτήτων που εξήγαγες.

Κανόνες:
- Επέστρεψε ένα αντικείμενο στη λίστα `results` για ΚΑΘΕ `chunk_id` της εισόδου, αντιγράφοντας το `chunk_id` ΑΚΡΙΒΩΣ όπως δόθηκε.
- Χρησιμοποίησε τα ίδια ακριβώς ονόματα οντοτήτων στα source/target των σχέσεων.
- Μην αναμειγνύεις πληροφορίες από διαφορετικά chunks μέσα στο ίδιο `chunk_id`.
- Μην επινοείς πληροφορίες που δεν υπάρχουν στο κείμενο.
- Αν ένα απόσπασμα είναι βιβλιογραφία, περιεχόμενα ή δεν περιέχει ουσιαστικές σχέσεις, επέστρεψε λίγες ή κενές λίστες για αυτό το `chunk_id`.
- Γράψε τις περιγραφές και τις ετικέτες σχέσεων στα Ελληνικά (κράτα τα διεθνή τεχνικά ονόματα/ακρωνύμια όπως είναι, π.χ. LiDAR, SLAM, Ohm's Law, Gemini).
"""


# =============================================================================
# ΣΧΗΜΑ ΔΕΔΟΜΕΝΩΝ (PYDANTIC MODELS)
# =============================================================================
class Entity(BaseModel):
    name: str = Field(description="Κανονικοποιημένο όνομα της οντότητας")
    type: str = Field(
        description="Κατηγορία (π.χ. Έννοια, Τεχνολογία, Αλγόριθμος, Συσκευή, Οργανισμός, Πρόσωπο, Μέτρηση, Νόμος)"
    )
    description: str = Field(description="Σύντομη περιγραφή της οντότητας με βάση το απόσπασμα")


class Relationship(BaseModel):
    source: str = Field(description="Όνομα της οντότητας-αφετηρίας")
    relation: str = Field(
        description="Σύντομη ετικέτα σχέσης σε ΚΕΦΑΛΑΙΑ με underscores (π.χ. ΧΡΗΣΙΜΟΠΟΙΕΙ, ΕΠΗΡΕΑΖΕΙ, ΑΠΟΤΕΛΕΙΤΑΙ_ΑΠΟ)"
    )
    target: str = Field(description="Όνομα της οντότητας-στόχου")
    description: str = Field(description="Σύντομη εξήγηση της σχέσης με βάση το απόσπασμα")
    weight: float = Field(
        default=1.0,
        ge=0.0,
        le=10.0,
        description="Ισχύς/σημαντικότητα της σχέσης από 1.0 (αδύναμη) έως 10.0 (πολύ ισχυρή)",
    )


class ChunkExtraction(BaseModel):
    chunk_id: str = Field(description="Το ακριβές chunk_id του αποσπάσματος όπως δόθηκε στην είσοδο")
    entities: list[Entity] = Field(description="Λίστα οντοτήτων που εντοπίστηκαν στο απόσπασμα")
    relationships: list[Relationship] = Field(description="Λίστα σχέσεων μεταξύ των οντοτήτων")


class BatchGraphExtraction(BaseModel):
    results: list[ChunkExtraction] = Field(
        description="Αποτελέσματα εξαγωγής για ΚΑΘΕ chunk_id της εισόδου"
    )


# =============================================================================
# ΒΗΜΑ 1: ΚΑΘΑΡΙΣΜΟΣ & ΥΒΡΙΔΙΚΟ CHUNKING (#2 Structure-aware + #1 Fallback)
# =============================================================================
def clean_markdown(text: str) -> str:
    """Καθαρίζει περιττά links εικόνων και HTML comments από το Markdown του pymupdf4llm."""
    text = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", text)
    text = re.sub(r"<!--\s*(Start|End) of picture text\s*-->", "", text)
    text = text.replace("<br>", " ")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_into_semantic_blocks(md_text: str) -> list[dict]:
    """
    Τρόπος #2 (Structure-aware): Χωρίζει το Markdown σε λογικά blocks
    (heading, table, paragraph) ώστε να μην κόβονται πίνακες ή επικεφαλίδες στα τυφλά.
    """
    lines = md_text.splitlines()
    blocks: list[dict] = []
    i = 0

    while i < len(lines):
        stripped = lines[i].strip()
        if not stripped:
            i += 1
            continue

        # 1. Πίνακας Markdown
        if stripped.startswith("|"):
            table_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                table_lines.append(lines[i].strip())
                i += 1
            blocks.append({"type": "table", "text": "\n".join(table_lines)})
            continue

        # 2. Επικεφαλίδα Markdown
        if re.match(r"^#{1,6}\s+", stripped):
            clean_heading = re.sub(r"^#{1,6}\s+", "", stripped).replace("**", "").strip()
            blocks.append({"type": "heading", "text": stripped, "title": clean_heading})
            i += 1
            continue

        # 3. Κανονική παράγραφος
        para_lines = []
        while i < len(lines):
            cur = lines[i].strip()
            if not cur or cur.startswith("|") or re.match(r"^#{1,6}\s+", cur):
                break
            para_lines.append(cur)
            i += 1
        blocks.append({"type": "paragraph", "text": " ".join(para_lines)})

    return blocks


def split_large_table(table_text: str, max_chars: int) -> list[str]:
    """Αν ένας πίνακας ξεπερνά το όριο, τον σπάει ανά γραμμές κρατώντας πάντα τις κεφαλίδες."""
    if len(table_text) <= max_chars:
        return [table_text]

    lines = table_text.splitlines()
    if len(lines) <= 3:
        return [table_text]

    header = lines[:2]
    rows = lines[2:]
    parts: list[str] = []
    current_rows = list(header)

    for row in rows:
        candidate = "\n".join(current_rows + [row])
        if len(candidate) > max_chars and len(current_rows) > 2:
            parts.append("\n".join(current_rows))
            current_rows = list(header) + [row]
        else:
            current_rows.append(row)

    if len(current_rows) > 2:
        parts.append("\n".join(current_rows))
    return parts


def split_long_paragraph(paragraph: str, max_chars: int, overlap: int) -> list[str]:
    """
    Δίχτυ ασφαλείας (#1 Recursive / Sentence-boundary fallback):
    Αν μια μεμονωμένη παράγραφος είναι μεγαλύτερη από max_chars, τη σπάει σε όρια προτάσεων
    με overlap ώστε να μη χάνονται σχέσεις στα σύνορα των chunks.
    """
    if len(paragraph) <= max_chars:
        return [paragraph]

    sentences = re.split(r"(?<=[.!?;])\s+", paragraph)
    parts: list[str] = []
    current = ""

    for sent in sentences:
        if not current:
            current = sent
        elif len(current) + 1 + len(sent) <= max_chars:
            current = f"{current} {sent}"
        else:
            parts.append(current.strip())
            tail = current[-overlap:] if overlap > 0 and len(current) > overlap else ""
            first_space = tail.find(" ")
            overlap_str = tail[first_space + 1 :].strip() if first_space != -1 else ""
            current = f"...{overlap_str} {sent}".strip() if overlap_str else sent

    if current.strip():
        parts.append(current.strip())
    return parts


def build_chunks_from_blocks(
    blocks: list[dict],
    source_name: str,
    page_num: int,
    initial_section: str,
) -> tuple[list[dict], str]:
    """Συνθέτει chunks από τα blocks μιας σελίδας διατηρώντας ενότητα, πίνακες και overlap."""
    chunks: list[dict] = []
    current_section = initial_section
    buffer: list[str] = []
    buffer_has_table = False

    def flush_buffer(keep_overlap: bool = True):
        nonlocal buffer, buffer_has_table
        if not buffer:
            return
        text = "\n\n".join(buffer).strip()
        if len(text) >= MIN_CHUNK_CHARS or buffer_has_table:
            chunks.append(
                {
                    "text": text,
                    "metadata": {
                        "source": source_name,
                        "page": page_num,
                        "section": current_section,
                        "content_type": "table" if buffer_has_table else "text",
                    },
                }
            )
        if keep_overlap and not buffer_has_table and len(text) > CHUNK_OVERLAP:
            tail = text[-CHUNK_OVERLAP:]
            first_space = tail.find(" ")
            overlap_text = tail[first_space + 1 :].strip() if first_space != -1 else ""
            buffer = [f"...{overlap_text}"] if overlap_text else []
        else:
            buffer = []
        buffer_has_table = False

    for block in blocks:
        btype = block["type"]
        btext = block["text"]

        if btype == "heading":
            if sum(len(x) for x in buffer) > CHUNK_SIZE // 2:
                flush_buffer(keep_overlap=False)
            current_section = block["title"]
            buffer.append(btext)
            continue

        if btype == "table":
            for part in split_large_table(btext, CHUNK_SIZE + 300):
                if buffer and sum(len(x) for x in buffer) + len(part) > CHUNK_SIZE:
                    flush_buffer(keep_overlap=False)
                buffer.append(part)
                buffer_has_table = True
                if len(part) > CHUNK_SIZE // 2:
                    flush_buffer(keep_overlap=False)
            continue

        # Κανονική παράγραφος (με fallback αν είναι πολύ μεγάλη)
        for piece in split_long_paragraph(btext, CHUNK_SIZE, CHUNK_OVERLAP):
            if buffer and sum(len(x) for x in buffer) + len(piece) > CHUNK_SIZE:
                flush_buffer(keep_overlap=True)
            buffer.append(piece)

    if buffer:
        joined = "\n\n".join(buffer).strip()
        if joined and not (len(buffer) == 1 and joined.startswith("...")):
            flush_buffer(keep_overlap=False)

    return chunks, current_section


def make_chunk_hash(source: str, page: int, text: str) -> str:
    """Δημιουργεί σταθερό hash ώστε η cache να θυμάται κάθε chunk ανεξάρτητα από τη σειρά των PDF."""
    raw = f"{source}|{page}|{text}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def chunk_pdfs(pdf_paths: list[Path]) -> list[dict]:
    """Διαβάζει τα PDF με pymupdf4llm και παράγει τη λίστα όλων των chunks."""
    all_chunks: list[dict] = []

    for pdf_path in pdf_paths:
        print(f"Ανάγνωση με pymupdf4llm: {pdf_path.name}")
        pages = pymupdf4llm.to_markdown(str(pdf_path), page_chunks=True)
        current_section = "Εισαγωγή"
        pdf_chunk_count = 0

        for page_idx, page_data in enumerate(pages, start=1):
            page_num = page_data.get("metadata", {}).get("page", page_idx)
            md_text = clean_markdown(page_data.get("text", ""))
            if not md_text:
                continue

            blocks = split_into_semantic_blocks(md_text)
            page_chunks, current_section = build_chunks_from_blocks(
                blocks=blocks,
                source_name=pdf_path.name,
                page_num=page_num,
                initial_section=current_section,
            )

            for local_idx, ch in enumerate(page_chunks, start=1):
                chunk_hash = make_chunk_hash(pdf_path.name, page_num, ch["text"])
                ch["chunk_id"] = f"{pdf_path.stem}_p{page_num:03d}_c{local_idx:02d}_{chunk_hash[:6]}"
                ch["chunk_hash"] = chunk_hash
                all_chunks.append(ch)
                pdf_chunk_count += 1

        print(f"  -> {len(pages)} σελίδες, {pdf_chunk_count} chunks.")

    return all_chunks


# =============================================================================
# ΒΗΜΑ 2: BATCHED ΕΞΑΓΩΓΗ ΟΝΤΟΤΗΤΩΝ & ΣΧΕΣΕΩΝ ΜΕ CACHE, RETRY & FALLBACK
# =============================================================================
def call_gemini_with_fallback(
    client: genai.Client,
    contents: str,
    max_retries_per_model: int = 2,
    base_delay: float = 2.0,
) -> tuple[BatchGraphExtraction, str]:
    """
    Καλεί το PRIMARY_MODEL (gemini-2.5-flash-lite) με retries και, αν συνεχίσει
    να αποτυγχάνει (429/500/503/504 ή 404), μεταβαίνει αυτόματα στο fallback (gemini-2.5-flash).
    """
    last_error: Exception | None = None

    for model_idx, model_name in enumerate(FALLBACK_MODELS):
        for attempt in range(max_retries_per_model + 1):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_INSTRUCTION,
                        response_mime_type="application/json",
                        response_schema=BatchGraphExtraction,
                        temperature=0.0,
                    ),
                )
                parsed = (
                    response.parsed
                    if response.parsed is not None
                    else BatchGraphExtraction.model_validate_json(response.text)
                )
                return parsed, model_name
            except errors.APIError as e:
                last_error = e
                if e.code == 404:
                    print(f"    Το μοντέλο {model_name} δεν είναι διαθέσιμο (404). Μετάβαση στο fallback...")
                    break
                if e.code in (429, 500, 503, 504):
                    if attempt < max_retries_per_model:
                        wait = base_delay * (2**attempt) + random.uniform(0.2, 1.0)
                        print(
                            f"    Προσωρινό σφάλμα ({e.code}) στο {model_name}. "
                            f"Επανάληψη {attempt + 1}/{max_retries_per_model} σε {wait:.1f}s..."
                        )
                        time.sleep(wait)
                        continue
                    if model_idx < len(FALLBACK_MODELS) - 1:
                        next_model = FALLBACK_MODELS[model_idx + 1]
                        print(
                            f"    Εξαντλήθηκαν οι προσπάθειες στο {model_name} ({e.code}). "
                            f"Fallback σε {next_model}..."
                        )
                        break
                raise

    raise last_error if last_error is not None else RuntimeError("Αποτυχία σε όλα τα μοντέλα Gemini.")


def build_batch_prompt(batch: list[dict]) -> str:
    """Συνθέτει ένα ενιαίο prompt για όλα τα chunks ενός batch."""
    parts = [
        f"Εξήγαγε οντότητες και σχέσεις για τα παρακάτω {len(batch)} αποσπάσματα. "
        "Επέστρεψε ακριβώς ένα στοιχείο στο `results` για κάθε `chunk_id`.\n"
    ]
    for ch in batch:
        meta = ch["metadata"]
        parts.append(
            f"=== CHUNK START ===\n"
            f"chunk_id: {ch['chunk_id']}\n"
            f"Πηγή: {meta['source']} | Σελίδα: {meta['page']} | Ενότητα: {meta['section']}\n"
            f"Κείμενο:\n{ch['text']}\n"
            f"=== CHUNK END ===\n"
        )
    return "\n".join(parts)


def extract_batch_graph(client: genai.Client, batch: list[dict]) -> tuple[dict[str, dict], str]:
    """Καλεί το Gemini για ένα batch chunks και επιστρέφει dict {chunk_id: {entities, relationships}}."""
    prompt = build_batch_prompt(batch)
    parsed, used_model = call_gemini_with_fallback(client, prompt)

    mapped: dict[str, dict] = {}
    for item in parsed.results:
        mapped[item.chunk_id] = {
            "entities": [e.model_dump() for e in item.entities],
            "relationships": [r.model_dump() for r in item.relationships],
        }
    return mapped, used_model


def load_cache() -> dict[str, dict]:
    if EXTRACTIONS_CACHE_FILE.exists():
        return json.loads(EXTRACTIONS_CACHE_FILE.read_text(encoding="utf-8"))
    return {}


def save_cache(cache: dict[str, dict]) -> None:
    EXTRACTIONS_CACHE_FILE.write_text(
        json.dumps(cache, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def run_extractions(chunks: list[dict], batch_size: int = BATCH_SIZE, force: bool = False) -> list[dict]:
    """Εξάγει οντότητες & σχέσεις σε batches, αξιοποιώντας πλήρως την υπάρχουσα cache."""
    load_dotenv(BASE_DIR / ".env")
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your_api_key_here":
        raise RuntimeError("Βάλε πρώτα το πραγματικό σου GEMINI_API_KEY στο αρχείο .env!")

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(api_version="v1beta"),
    )
    cache = {} if force else load_cache()

    pending_chunks = [ch for ch in chunks if ch["chunk_hash"] not in cache]
    cache_hits = len(chunks) - len(pending_chunks)
    api_calls = 0

    print(f"Ήδη στην cache: {cache_hits}/{len(chunks)} chunks | Απομένουν για API: {len(pending_chunks)} chunks")

    # 1. Ομαδοποιούμε μόνο όσα chunks λείπουν σε batches
    batches = [pending_chunks[i : i + batch_size] for i in range(0, len(pending_chunks), batch_size)]

    for b_idx, batch in enumerate(batches, start=1):
        print(f"\n[Batch {b_idx:02d}/{len(batches):02d}] Αποστολή {len(batch)} chunks...")
        mapped, used_model = extract_batch_graph(client, batch)
        api_calls += 1

        missing_chunks: list[dict] = []
        for ch in batch:
            cid = ch["chunk_id"]
            meta = ch["metadata"]
            if cid in mapped:
                data = mapped[cid]
                cache[ch["chunk_hash"]] = data
                print(
                    f"  -> ({used_model}) {meta['source']} (σελ. {meta['page']}) "
                    f"[{cid}]: {len(data['entities'])} οντότητες, {len(data['relationships'])} σχέσεις"
                )
            else:
                missing_chunks.append(ch)

        # Αν το μοντέλο παρέλειψε κάποιο chunk_id μέσα στο batch, το ζητάμε μόνο του
        for ch in missing_chunks:
            cid = ch["chunk_id"]
            meta = ch["metadata"]
            print(f"  -> Προσοχή: το batch παρέλειψε το {cid}. Μεμονωμένη επανάληψη...")
            retry_map, retry_model = extract_batch_graph(client, [ch])
            api_calls += 1
            if cid in retry_map:
                data = retry_map[cid]
                cache[ch["chunk_hash"]] = data
                print(
                    f"     OK ({retry_model}) {meta['source']} (σελ. {meta['page']}): "
                    f"{len(data['entities'])} οντότητες, {len(data['relationships'])} σχέσεις"
                )
            else:
                print(f"     Σφάλμα: Δεν επεστράφη ξανά το {cid}. Θα ξαναδοκιμαστεί στην επόμενη εκτέλεση.")

        # Checkpointing: αποθήκευση cache αμέσως μετά από κάθε batch
        save_cache(cache)

        if b_idx < len(batches):
            time.sleep(API_PACING_SECONDS)

    # 2. Συνθέτουμε τη λίστα εξαγωγών με την αρχική σειρά των chunks
    extractions: list[dict] = []
    for ch in chunks:
        if ch["chunk_hash"] not in cache:
            continue
        data = cache[ch["chunk_hash"]]
        extractions.append(
            {
                "chunk_id": ch["chunk_id"],
                "chunk_hash": ch["chunk_hash"],
                "metadata": ch["metadata"],
                "entities": data["entities"],
                "relationships": data["relationships"],
            }
        )

    print(f"\nΣύνοψη εξαγωγής: {api_calls} κλήσεις API (batches), {cache_hits} chunks από cache.")
    return extractions


# =============================================================================
# ΚΥΡΙΟ ΠΡΟΓΡΑΜΜΑ
# =============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Μάθημα 2: Chunking PDF με pymupdf4llm και εξαγωγή οντοτήτων/σχέσεων για GraphRAG."
    )
    parser.add_argument(
        "--chunk-only",
        action="store_true",
        help="Εκτελεί μόνο το chunking (0 κλήσεις API) και αποθηκεύει το graph_data/chunks.json.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Όριο chunks για εξαγωγή με LLM (π.χ. --limit 5 για γρήγορη δοκιμή).",
    )
    parser.add_argument(
        "--file",
        type=str,
        default=None,
        help="Επεξεργασία μόνο ενός συγκεκριμένου PDF από τον φάκελο documents/.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help=f"Πλήθος chunks ανά API call (προεπιλογή: {BATCH_SIZE}).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Αγνοεί την cache και ξανατρέχει την εξαγωγή με το LLM.",
    )
    args = parser.parse_args()

    GRAPH_DATA_DIR.mkdir(parents=True, exist_ok=True)

    if args.file:
        target = DOCUMENTS_DIR / args.file
        if not target.exists():
            print(f"Σφάλμα: Δεν βρέθηκε το αρχείο {target}")
            return
        pdf_paths = [target]
    else:
        pdf_paths = sorted(DOCUMENTS_DIR.glob("*.pdf"))

    if not pdf_paths:
        print(f"Δεν βρέθηκαν αρχεία PDF στον φάκελο {DOCUMENTS_DIR}")
        return

    # 1. Parsing & Chunking με pymupdf4llm
    print("=== Βήμα 1: Ανάγνωση PDF & Υβριδικό Chunking (pymupdf4llm) ===")
    chunks = chunk_pdfs(pdf_paths)
    CHUNKS_FILE.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nΑποθηκεύτηκαν {len(chunks)} chunks στο {CHUNKS_FILE}")

    if args.chunk_only:
        print("Ολοκληρώθηκε (--chunk-only). Δες το graph_data/chunks.json πριν τρέξεις την εξαγωγή LLM.")
        return

    # 2. Εξαγωγή οντοτήτων & σχέσεων (Batched με fallback)
    target_chunks = chunks[: args.limit] if args.limit else chunks
    print(
        f"\n=== Βήμα 2: Batched Εξαγωγή ({len(target_chunks)} chunks, batch_size={args.batch_size}, "
        f"{PRIMARY_MODEL} -> fallback {FALLBACK_MODELS[1]}) ==="
    )
    extractions = run_extractions(target_chunks, batch_size=max(1, args.batch_size), force=args.force)

    EXTRACTIONS_FILE.write_text(
        json.dumps(extractions, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    total_entities = sum(len(x["entities"]) for x in extractions)
    total_rels = sum(len(x["relationships"]) for x in extractions)
    print(f"\nΟλοκληρώθηκε! Αποθηκεύτηκαν στο {EXTRACTIONS_FILE}:")
    print(f"  - Chunks: {len(extractions)}")
    print(f"  - Ακατέργαστες οντότητες (πριν το Entity Resolution): {total_entities}")
    print(f"  - Ακατέργαστες σχέσεις: {total_rels}")


if __name__ == "__main__":
    main()
