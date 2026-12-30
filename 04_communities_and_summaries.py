import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import chromadb
import networkx as nx
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field

# =============================================================================
# ΡΥΘΜΙΣΕΙΣ (CONFIG)
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent
GRAPH_DATA_DIR = BASE_DIR / "graph_data"
CHROMA_DIR = BASE_DIR / "chroma_db"

GRAPHML_FILE = GRAPH_DATA_DIR / "knowledge_graph.graphml"
COMMUNITIES_FILE = GRAPH_DATA_DIR / "communities.json"
COMMUNITIES_CACHE_FILE = GRAPH_DATA_DIR / "communities_cache.json"

COMMUNITIES_COLLECTION = "graphrag_communities"

PRIMARY_MODEL = "gemini-2.5-flash-lite"
FALLBACK_MODELS = ["gemini-2.5-flash-lite", "gemini-2.5-flash"]
EMBEDDING_MODEL = "gemini-embedding-001"

MIN_COMMUNITY_SIZE = 4
LOUVAIN_RESOLUTION = 1.0
LOUVAIN_SEED = 42
SUMMARY_BATCH_SIZE = 4
EMBED_BATCH_SIZE = 20
API_PACING_SECONDS = 0.8

SYSTEM_INSTRUCTION = """Είσαι ειδικός ανάλυσης Γράφων Γνώσης (Knowledge Graphs) για GraphRAG.
Θα λάβεις μια ομάδα (batch) από κοινότητες (communities) ενός γράφου γνώσης.
Κάθε κοινότητα περιλαμβάνει ένα `community_id`, τις σημαντικότερες οντότητες (κόμβους) και τις σχέσεις (ακμές) τους.

Για ΚΑΘΕ κοινότητα ξεχωριστά, σύνταξε ένα Community Report στα Ελληνικά με:
1. `title`: σύντομο, καθαρό θεματικό τίτλο (4–10 λέξεις).
2. `summary`: περιεκτική περίληψη (3–5 προτάσεις) που εξηγεί το κεντρικό θέμα της κοινότητας και πώς συνδέονται οι έννοιες μεταξύ τους.
3. `key_findings`: 3 έως 5 βασικά συμπεράσματα / σημεία γνώσης.
4. `rating`: βαθμολογία σημαντικότητας / πληροφοριακού πλούτου από 1.0 έως 10.0.

Κανόνες:
- Αντέγραψε το `community_id` ΑΚΡΙΒΩΣ όπως δόθηκε.
- Βασίσου ΜΟΝΟ στις οντότητες και σχέσεις που παρέχονται. Μην επινοείς στοιχεία.
- Κράτα τα διεθνή τεχνικά ονόματα/ακρωνύμια όπου χρειάζεται (π.χ. LiDAR, SLAM, Ohm, Volt).
"""


# =============================================================================
# ΣΧΗΜΑ ΔΕΔΟΜΕΝΩΝ (PYDANTIC MODELS)
# =============================================================================
class CommunityReport(BaseModel):
    community_id: str = Field(description="Το ακριβές community_id της κοινότητας (π.χ. C01)")
    title: str = Field(description="Σύντομος θεματικός τίτλος της κοινότητας στα Ελληνικά")
    summary: str = Field(description="Περιεκτική περίληψη (3–5 προτάσεις) της κοινότητας")
    key_findings: list[str] = Field(description="3 έως 5 βασικά σημεία / συμπεράσματα")
    rating: float = Field(
        default=5.0,
        ge=1.0,
        le=10.0,
        description="Σημαντικότητα / πληροφοριακός πλούτος από 1.0 έως 10.0",
    )


class BatchCommunityReports(BaseModel):
    reports: list[CommunityReport] = Field(
        description="Λίστα Community Reports — ακριβώς ένα για κάθε community_id της εισόδου"
    )


# =============================================================================
# ΒΗΜΑ 1: ΕΝΤΟΠΙΣΜΟΣ ΚΟΙΝΟΤΗΤΩΝ (LOUVAIN)
# =============================================================================
def detect_communities(
    G: nx.DiGraph,
    min_size: int = MIN_COMMUNITY_SIZE,
    resolution: float = LOUVAIN_RESOLUTION,
) -> list[dict]:
    """
    Εντοπίζει θεματικές κοινότητες στον γράφο με τον αλγόριθμο Louvain (NetworkX).
    Κρατάει τις κοινότητες με τουλάχιστον `min_size` κόμβους, ταξινομημένες κατά μέγεθος.
    """
    U = G.to_undirected()
    raw_communities = nx.community.louvain_communities(
        U,
        weight="weight",
        resolution=resolution,
        seed=LOUVAIN_SEED,
    )

    filtered = sorted(
        (sorted(c) for c in raw_communities if len(c) >= min_size),
        key=len,
        reverse=True,
    )

    communities: list[dict] = []
    for idx, node_ids in enumerate(filtered, start=1):
        cid = f"C{idx:02d}"
        subG = G.subgraph(node_ids)

        # Κορυφαίες οντότητες εντός της κοινότητας βάσει συνδέσεων (degree)
        ranked_nodes = sorted(
            node_ids,
            key=lambda n: (subG.degree(n), G.nodes[n].get("mentions", 1)),
            reverse=True,
        )
        top_entities = [
            {
                "id": n,
                "name": G.nodes[n].get("name", n),
                "type": G.nodes[n].get("type", "Έννοια"),
                "description": G.nodes[n].get("description", ""),
                "degree": int(subG.degree(n)),
            }
            for n in ranked_nodes[:15]
        ]

        # Κορυφαίες εσωτερικές σχέσεις εντός της κοινότητας
        ranked_edges = sorted(
            subG.edges(data=True),
            key=lambda e: (float(e[2].get("weight", 1.0)), int(e[2].get("evidence_count", 1))),
            reverse=True,
        )
        top_edges = [
            {
                "source": G.nodes[u].get("name", u),
                "relation": d.get("relation", "ΣΧΕΤΙΖΕΤΑΙ_ΜΕ"),
                "target": G.nodes[v].get("name", v),
                "weight": float(d.get("weight", 1.0)),
                "description": d.get("description", ""),
            }
            for u, v, d in ranked_edges[:25]
        ]

        # Συγκεντρώνουμε τα πηγαία PDF της κοινότητας
        source_set: set[str] = set()
        for n in node_ids:
            raw_src = G.nodes[n].get("sources", "")
            for s in raw_src.split(" | "):
                if s.strip():
                    source_set.add(s.strip())

        fingerprint = hashlib.sha256("|".join(node_ids).encode("utf-8")).hexdigest()[:16]

        communities.append(
            {
                "community_id": cid,
                "fingerprint": fingerprint,
                "size": len(node_ids),
                "edge_count": subG.number_of_edges(),
                "sources": sorted(source_set),
                "node_ids": node_ids,
                "top_entities": top_entities,
                "top_edges": top_edges,
            }
        )

    return communities


# =============================================================================
# ΒΗΜΑ 2: ΠΑΡΑΓΩΓΗ COMMUNITY REPORTS (BATCHED + FALLBACK + CACHE)
# =============================================================================
def build_community_batch_prompt(batch: list[dict]) -> str:
    parts = [
        f"Δημιούργησε ένα Community Report για καθεμία από τις παρακάτω {len(batch)} κοινότητες.\n"
    ]
    for comm in batch:
        ent_lines = "\n".join(
            f"  - {e['name']} [{e['type']}]: {e['description'][:180]}"
            for e in comm["top_entities"]
        )
        edge_lines = "\n".join(
            f"  - ({r['source']}) --[{r['relation']}]--> ({r['target']}): {r['description'][:140]}"
            for r in comm["top_edges"]
        )
        parts.append(
            f"=== COMMUNITY START ===\n"
            f"community_id: {comm['community_id']}\n"
            f"Πλήθος κόμβων: {comm['size']} | Εσωτερικές ακμές: {comm['edge_count']}\n"
            f"Πηγές PDF: {', '.join(comm['sources'])}\n"
            f"Κύριες Οντότητες:\n{ent_lines}\n"
            f"Κύριες Σχέσεις:\n{edge_lines}\n"
            f"=== COMMUNITY END ===\n"
        )
    return "\n".join(parts)


def call_gemini_with_fallback(
    client: genai.Client,
    contents: str,
    max_retries_per_model: int = 2,
    base_delay: float = 2.0,
) -> tuple[BatchCommunityReports, str]:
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
                        response_schema=BatchCommunityReports,
                        temperature=0.0,
                    ),
                )
                parsed = (
                    response.parsed
                    if response.parsed is not None
                    else BatchCommunityReports.model_validate_json(response.text)
                )
                return parsed, model_name
            except errors.APIError as e:
                last_error = e
                if e.code == 404:
                    print(f"    Το μοντέλο {model_name} δεν είναι διαθέσιμο (404). Fallback...")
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
                        print(f"    Fallback από {model_name} σε {FALLBACK_MODELS[model_idx + 1]}...")
                        break
                raise

    raise last_error if last_error is not None else RuntimeError("Αποτυχία σε όλα τα μοντέλα Gemini.")


def load_cache() -> dict[str, dict]:
    if COMMUNITIES_CACHE_FILE.exists():
        return json.loads(COMMUNITIES_CACHE_FILE.read_text(encoding="utf-8"))
    return {}


def save_cache(cache: dict[str, dict]) -> None:
    COMMUNITIES_CACHE_FILE.write_text(
        json.dumps(cache, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def summarize_communities(
    communities: list[dict],
    genai_client: genai.Client,
    force: bool = False,
) -> list[dict]:
    cache = {} if force else load_cache()
    pending = [c for c in communities if c["fingerprint"] not in cache]
    cache_hits = len(communities) - len(pending)

    print(
        f"Ήδη στην cache: {cache_hits}/{len(communities)} κοινότητες | "
        f"Απομένουν για API: {len(pending)}"
    )

    batches = [pending[i : i + SUMMARY_BATCH_SIZE] for i in range(0, len(pending), SUMMARY_BATCH_SIZE)]
    api_calls = 0

    for b_idx, batch in enumerate(batches, start=1):
        print(f"\n[Batch {b_idx:02d}/{len(batches):02d}] Περιλήψεις για {len(batch)} κοινότητες...")
        prompt = build_community_batch_prompt(batch)
        parsed, used_model = call_gemini_with_fallback(genai_client, prompt)
        api_calls += 1

        report_map = {r.community_id: r.model_dump() for r in parsed.reports}

        for comm in batch:
            cid = comm["community_id"]
            if cid in report_map:
                rep = report_map[cid]
                cache[comm["fingerprint"]] = rep
                print(f"  -> ({used_model}) [{cid}] ({comm['size']} κόμβοι): {rep['title']} (rating={rep['rating']})")
            else:
                print(f"  -> Προσοχή: το batch παρέλειψε το {cid}. Μεμονωμένη επανάληψη...")
                single_parsed, single_model = call_gemini_with_fallback(
                    genai_client, build_community_batch_prompt([comm])
                )
                api_calls += 1
                if single_parsed.reports:
                    rep = single_parsed.reports[0].model_dump()
                    rep["community_id"] = cid
                    cache[comm["fingerprint"]] = rep
                    print(f"     OK ({single_model}) [{cid}]: {rep['title']}")

        save_cache(cache)
        if b_idx < len(batches):
            time.sleep(API_PACING_SECONDS)

    enriched: list[dict] = []
    for comm in communities:
        rep = cache.get(comm["fingerprint"])
        if not rep:
            continue
        enriched.append(
            {
                "community_id": comm["community_id"],
                "fingerprint": comm["fingerprint"],
                "size": comm["size"],
                "edge_count": comm["edge_count"],
                "sources": comm["sources"],
                "title": rep["title"],
                "summary": rep["summary"],
                "key_findings": rep["key_findings"],
                "rating": float(rep["rating"]),
                "node_ids": comm["node_ids"],
                "top_entity_names": [e["name"] for e in comm["top_entities"][:10]],
            }
        )

    print(f"\nΣύνοψη περιλήψεων: {api_calls} κλήσεις API, {cache_hits} από cache.")
    return enriched


# =============================================================================
# ΒΗΜΑ 3: EMBEDDINGS ΠΕΡΙΛΗΨΕΩΝ ΣΤΗ CHROMADB (graphrag_communities)
# =============================================================================
def embed_texts_with_retry(
    client: genai.Client,
    texts: list[str],
    max_retries: int = 5,
    base_delay: float = 2.0,
) -> list[list[float]]:
    for attempt in range(max_retries + 1):
        try:
            response = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=texts,
                config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
            )
            return [emb.values for emb in response.embeddings]
        except errors.APIError as e:
            if e.code in (429, 500, 503, 504) and attempt < max_retries:
                wait = base_delay * (2**attempt) + random.uniform(0.2, 1.0)
                print(f"    Προσωρινό σφάλμα Embeddings API ({e.code}). Επανάληψη σε {wait:.1f}s...")
                time.sleep(wait)
            else:
                raise
    raise RuntimeError("Αποτυχία δημιουργίας embeddings κοινοτήτων.")


def index_communities_in_chroma(
    communities: list[dict],
    genai_client: genai.Client,
    reset: bool = False,
) -> None:
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    if reset:
        try:
            chroma_client.delete_collection(COMMUNITIES_COLLECTION)
        except Exception:
            pass

    collection = chroma_client.get_or_create_collection(
        name=COMMUNITIES_COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )

    records = [
        {
            "id": c["community_id"],
            "text": (
                f"Κοινότητα {c['community_id']} — {c['title']}\n"
                f"Περίληψη: {c['summary']}\n"
                f"Κύρια ευρήματα:\n- " + "\n- ".join(c["key_findings"])
            ),
            "metadata": {
                "community_id": c["community_id"],
                "title": c["title"],
                "size": int(c["size"]),
                "rating": float(c["rating"]),
                "sources": " | ".join(c["sources"]),
                "top_entities": ", ".join(c["top_entity_names"]),
            },
        }
        for c in communities
    ]

    existing_ids = set(collection.get(include=[])["ids"])
    pending = [r for r in records if r["id"] not in existing_ids or reset]

    print(
        f"  Συλλογή '{COMMUNITIES_COLLECTION}': σύνολο {len(records)} | "
        f"ήδη στη βάση {len(existing_ids)} | προς embedding {len(pending)}"
    )

    for i in range(0, len(pending), EMBED_BATCH_SIZE):
        batch = pending[i : i + EMBED_BATCH_SIZE]
        vectors = embed_texts_with_retry(genai_client, [r["text"] for r in batch])
        collection.upsert(
            ids=[r["id"] for r in batch],
            documents=[r["text"] for r in batch],
            embeddings=vectors,
            metadatas=[r["metadata"] for r in batch],
        )
        print(f"    Αποθηκεύτηκαν {len(batch)} περιλήψεις κοινοτήτων στη ChromaDB.")


# =============================================================================
# ΚΥΡΙΟ ΠΡΟΓΡΑΜΜΑ
# =============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Μάθημα 4: Εντοπισμός κοινοτήτων (Louvain), Community Reports & Embeddings για Global Search."
    )
    parser.add_argument(
        "--detect-only",
        action="store_true",
        help="Εκτελεί μόνο τον εντοπισμό κοινοτήτων (0 API calls) και εμφανίζει τα θέματα.",
    )
    parser.add_argument(
        "--min-size",
        type=int,
        default=MIN_COMMUNITY_SIZE,
        help=f"Ελάχιστος αριθμός κόμβων ανά κοινότητα (προεπιλογή: {MIN_COMMUNITY_SIZE}).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Αγνοεί την cache και ξαναδημιουργεί όλες τις περιλήψεις.",
    )
    parser.add_argument(
        "--reset-db",
        action="store_true",
        help="Διαγράφει και ξαναχτίζει τη συλλογή graphrag_communities στη ChromaDB.",
    )
    args = parser.parse_args()

    if not GRAPHML_FILE.exists():
        print(f"Σφάλμα: Δεν βρέθηκε το {GRAPHML_FILE}. Τρέξε πρώτα το 03_build_graph_and_db.py!")
        return

    # 1. Εντοπισμός κοινοτήτων
    print("=== Βήμα 1: Εντοπισμός Κοινοτήτων (Louvain) ===")
    G = nx.read_graphml(str(GRAPHML_FILE))
    communities = detect_communities(G, min_size=args.min_size)
    print(f"Βρέθηκαν {len(communities)} σημαντικές κοινότητες (>= {args.min_size} κόμβοι):\n")
    for c in communities:
        top_names = ", ".join(e["name"] for e in c["top_entities"][:5])
        print(f"  [{c['community_id']}] {c['size']:2d} κόμβοι | {c['edge_count']:2d} ακμές | Top: {top_names}")

    if args.detect_only:
        print("\nΟλοκληρώθηκε (--detect-only). Τρέξε χωρίς --detect-only για περιλήψεις LLM & ChromaDB.")
        return

    # 2. Σύνδεση με Gemini API
    load_dotenv(BASE_DIR / ".env")
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your_api_key_here":
        print("Σφάλμα: Βάλε πρώτα το πραγματικό σου GEMINI_API_KEY στο αρχείο .env!")
        return

    genai_client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(api_version="v1beta"),
    )

    # 3. Παραγωγή Community Reports
    print(
        f"\n=== Βήμα 2: Community Reports ({PRIMARY_MODEL} -> fallback {FALLBACK_MODELS[1]}) ==="
    )
    enriched = summarize_communities(communities, genai_client, force=args.force)
    COMMUNITIES_FILE.write_text(json.dumps(enriched, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Αποθηκεύτηκαν {len(enriched)} Community Reports στο {COMMUNITIES_FILE}")

    # 4. Embeddings στη ChromaDB
    print(f"\n=== Βήμα 3: Embeddings Κοινοτήτων ({EMBEDDING_MODEL}) -> ChromaDB ===")
    index_communities_in_chroma(enriched, genai_client, reset=args.reset_db)
    print(f"\nΟλοκληρώθηκε! Η συλλογή '{COMMUNITIES_COLLECTION}' είναι έτοιμη για Global Search (Μάθημα 5).")


if __name__ == "__main__":
    main()
