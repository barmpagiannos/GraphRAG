import argparse
import os
import random
import time
from collections import Counter
from pathlib import Path
from typing import Literal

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

CHUNKS_COLLECTION = "graphrag_chunks"
ENTITIES_COLLECTION = "graphrag_entities"
COMMUNITIES_COLLECTION = "graphrag_communities"

EMBEDDING_MODEL = "gemini-embedding-001"
CHAT_MODELS = ["gemini-2.5-flash", "gemini-2.5-flash-lite"]
ROUTER_MODELS = ["gemini-2.5-flash-lite", "gemini-2.5-flash"]

MAX_HISTORY_TURNS = 4

SYSTEM_INSTRUCTION = """Είσαι ένας βοηθός μελέτης και έρευνας GraphRAG που απαντά ΑΠΟΚΛΕΙΣΤΙΚΑ με βάση
το παρεχόμενο context από τον Γράφο Γνώσης (οντότητες, σχέσεις, κοινότητες) και τα αποσπάσματα εγγράφων.

Κανόνες:
1. Απάντησε πάντα στη γλώσσα που ρωτάει ο χρήστης (π.χ. στα Ελληνικά αν ρωτάει στα Ελληνικά, ακόμη κι αν οι πηγές είναι στα Αγγλικά).
2. Χρησιμοποίησε ΜΟΝΟ πληροφορίες που υπάρχουν στο παρεχόμενο context. Μην επινοείς στοιχεία.
3. Αν το context δεν επαρκεί για να απαντήσεις, πες το ξεκάθαρα.
4. Ανέφερε ρητά τις πηγές σου μέσα στην απάντηση (π.χ. αρχείο PDF & σελίδα, ή κοινότητες C0X).
5. Όταν υπάρχουν σχέσεις γράφου (triples), αξιοποίησέ τες για να εξηγήσεις καθαρά πώς συνδέονται οι έννοιες μεταξύ τους.
"""


# =============================================================================
# AUTO-ROUTER SCHEMA
# =============================================================================
class RouteDecision(BaseModel):
    mode: Literal["local", "global"] = Field(
        description="'local' για στοχευμένες ερωτήσεις για συγκεκριμένες έννοιες/σχέσεις, "
        "'global' για ευρείες ερωτήσεις σύνθεσης σε όλη τη βιβλιοθήκη εγγράφων."
    )
    reason: str = Field(description="Σύντομη αιτιολόγηση (1 πρόταση στα Ελληνικά)")


# =============================================================================
# ΣΥΝΔΕΣΗ ΜΕ GEMINI API
# =============================================================================
def get_genai_client() -> genai.Client:
    load_dotenv(BASE_DIR / ".env")
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your_api_key_here":
        raise RuntimeError("Βάλε πρώτα το πραγματικό σου GEMINI_API_KEY στο αρχείο .env!")
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(api_version="v1beta"),
    )


def embed_query(client: genai.Client, query: str, max_retries: int = 4) -> list[float]:
    for attempt in range(max_retries + 1):
        try:
            response = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=query,
                config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
            )
            return response.embeddings[0].values
        except errors.APIError as e:
            if e.code in (429, 500, 503, 504) and attempt < max_retries:
                time.sleep(1.5 * (2**attempt) + random.uniform(0.2, 0.8))
            else:
                raise
    raise RuntimeError("Αποτυχία δημιουργίας query embedding.")


def route_query(client: genai.Client, query: str) -> RouteDecision:
    prompt = (
        "Κατάταξε την παρακάτω ερώτηση χρήστη σε 'local' ή 'global' για ένα σύστημα GraphRAG.\n"
        "- 'local': ρωτάει για συγκεκριμένη έννοια, συσκευή, αλγόριθμο, πρόσωπο, τύπο ή πώς συνδέονται 2–3 έννοιες.\n"
        "- 'global': ζητάει γενική επισκόπηση, κύρια θέματα, σύγκριση πολλών εγγράφων ή περίληψη όλου του υλικού.\n\n"
        f"Ερώτηση: {query}"
    )
    for model_name in ROUTER_MODELS:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=RouteDecision,
                    temperature=0.0,
                ),
            )
            if response.parsed is not None:
                return response.parsed
            return RouteDecision.model_validate_json(response.text)
        except errors.APIError:
            continue
    return RouteDecision(mode="local", reason="Προεπιλογή λόγω προσωρινού σφάλματος router.")


def generate_answer(client: genai.Client, prompt: str, max_retries_per_model: int = 2) -> tuple[str, str]:
    """Παράγει απάντηση με retry + fallback ανάμεσα στα CHAT_MODELS."""
    last_err: Exception | None = None
    for model_name in CHAT_MODELS:
        for attempt in range(max_retries_per_model + 1):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_INSTRUCTION,
                        temperature=0.2,
                    ),
                )
                return (response.text or "").strip(), model_name
            except errors.APIError as e:
                last_err = e
                if e.code == 404:
                    break
                if e.code in (429, 500, 503, 504) and attempt < max_retries_per_model:
                    wait = 2.0 * (2**attempt) + random.uniform(0.2, 0.8)
                    print(f"  [Προσωρινό σφάλμα {e.code} στο {model_name}, επανάληψη σε {wait:.1f}s...]")
                    time.sleep(wait)
                    continue
                if e.code in (429, 500, 503, 504):
                    break
                raise
    raise last_err if last_err is not None else RuntimeError("Αποτυχία παραγωγής απάντησης.")


# =============================================================================
# ΑΝΑΚΤΗΣΗ (VECTOR / LOCAL / GLOBAL)
# =============================================================================
def vector_retrieve(chroma_client: chromadb.PersistentClient, query_vec: list[float], top_k: int = 5) -> list[dict]:
    col = chroma_client.get_collection(CHUNKS_COLLECTION)
    res = col.query(
        query_embeddings=[query_vec],
        n_results=min(top_k, col.count()),
        include=["documents", "metadatas", "distances"],
    )
    items = []
    for cid, doc, meta, dist in zip(
        res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        items.append(
            {
                "chunk_id": cid,
                "similarity": round(1.0 - float(dist), 4),
                "source": meta.get("source", ""),
                "page": meta.get("page", 0),
                "section": meta.get("section", ""),
                "text": doc,
            }
        )
    return items


def local_retrieve(
    G: nx.DiGraph,
    chroma_client: chromadb.PersistentClient,
    query_vec: list[float],
    top_entities: int = 5,
    hops: int = 1,
    max_edges: int = 15,
    max_chunks: int = 5,
) -> dict:
    ent_col = chroma_client.get_collection(ENTITIES_COLLECTION)
    chunk_col = chroma_client.get_collection(CHUNKS_COLLECTION)

    res = ent_col.query(
        query_embeddings=[query_vec],
        n_results=min(top_entities, ent_col.count()),
        include=["metadatas", "distances"],
    )

    seed_entities: list[dict] = []
    seed_ids: set[str] = set()
    chunk_votes: Counter = Counter()

    for eid, _, dist in zip(res["ids"][0], res["metadatas"][0], res["distances"][0]):
        if eid not in G:
            continue
        seed_ids.add(eid)
        seed_entities.append(
            {
                "id": eid,
                "name": G.nodes[eid].get("name", eid),
                "type": G.nodes[eid].get("type", "Έννοια"),
                "description": G.nodes[eid].get("description", ""),
                "similarity": round(1.0 - float(dist), 4),
            }
        )
        for cid in (G.nodes[eid].get("chunk_ids") or "").split(","):
            if cid.strip():
                chunk_votes[cid.strip()] += 2

    visited = set(seed_ids)
    frontier = set(seed_ids)
    for _ in range(max(1, hops)):
        next_frontier: set[str] = set()
        for node in frontier:
            neighbors = set(G.successors(node)) | set(G.predecessors(node))
            next_frontier.update(neighbors - visited)
        visited.update(next_frontier)
        frontier = next_frontier

    triples: list[dict] = []
    for u, v, data in G.subgraph(visited).edges(data=True):
        touches_seed = int(u in seed_ids) + int(v in seed_ids)
        if touches_seed == 0:
            continue
        triples.append(
            {
                "source": G.nodes[u].get("name", u),
                "relation": data.get("relation", "ΣΧΕΤΙΖΕΤΑΙ_ΜΕ"),
                "target": G.nodes[v].get("name", v),
                "weight": float(data.get("weight", 1.0)),
                "evidence_count": int(data.get("evidence_count", 1)),
                "description": data.get("description", ""),
                "touches_seed": touches_seed,
                "chunk_ids": [c.strip() for c in (data.get("chunk_ids") or "").split(",") if c.strip()],
            }
        )

    triples.sort(key=lambda t: (t["touches_seed"], t["weight"], t["evidence_count"]), reverse=True)
    top_triples = triples[:max_edges]

    for t in top_triples:
        for cid in t["chunk_ids"]:
            chunk_votes[cid] += 1

    ranked_chunk_ids = [cid for cid, _ in chunk_votes.most_common(max_chunks)]
    chunks: list[dict] = []
    if ranked_chunk_ids:
        got = chunk_col.get(ids=ranked_chunk_ids, include=["documents", "metadatas"])
        doc_map = dict(zip(got["ids"], zip(got["documents"], got["metadatas"])))
        for cid in ranked_chunk_ids:
            if cid in doc_map:
                doc, meta = doc_map[cid]
                chunks.append(
                    {
                        "chunk_id": cid,
                        "graph_votes": chunk_votes[cid],
                        "source": meta.get("source", ""),
                        "page": meta.get("page", 0),
                        "section": meta.get("section", ""),
                        "text": doc,
                    }
                )

    return {"seed_entities": seed_entities, "triples": top_triples, "chunks": chunks}


def global_retrieve(
    chroma_client: chromadb.PersistentClient, query_vec: list[float], top_communities: int = 6
) -> list[dict]:
    col = chroma_client.get_collection(COMMUNITIES_COLLECTION)
    res = col.query(
        query_embeddings=[query_vec],
        n_results=min(top_communities, col.count()),
        include=["documents", "metadatas", "distances"],
    )
    items = []
    for cid, doc, meta, dist in zip(
        res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        items.append(
            {
                "community_id": cid,
                "similarity": round(1.0 - float(dist), 4),
                "title": meta.get("title", ""),
                "size": int(meta.get("size", 0)),
                "rating": float(meta.get("rating", 0.0)),
                "sources": meta.get("sources", ""),
                "text": doc,
            }
        )
    return items


# =============================================================================
# ΣΥΝΘΕΣΗ CONTEXT & PROMPT (AUGMENTATION)
# =============================================================================
def format_history(history: list[tuple[str, str]]) -> str:
    if not history:
        return ""
    lines = ["=== ΠΡΟΗΓΟΥΜΕΝΗ ΣΥΝΟΜΙΛΙΑ ==="]
    for q, a in history[-MAX_HISTORY_TURNS:]:
        lines.append(f"Χρήστης: {q}\nΒοηθός: {a[:500]}")
    return "\n".join(lines) + "\n\n"


def build_local_context(res: dict) -> str:
    ent_block = "\n".join(
        f"- {e['name']} [{e['type']}]: {e['description']}" for e in res["seed_entities"]
    )
    rel_block = "\n".join(
        f"- ({t['source']}) --[{t['relation']}]--> ({t['target']}): {t['description']}"
        for t in res["triples"]
    )
    chunk_block = "\n\n".join(
        f"[Απόσπασμα {i} | Αρχείο: {c['source']} | Σελίδα: {c['page']} | Ενότητα: {c['section']}]\n{c['text']}"
        for i, c in enumerate(res["chunks"], start=1)
    )
    return (
        f"[Οντότητες Γράφου]\n{ent_block or '(καμία)'}\n\n"
        f"[Σχέσεις / Triples Γράφου]\n{rel_block or '(καμία)'}\n\n"
        f"[Αποσπάσματα Εγγράφων]\n{chunk_block or '(κανένα)'}"
    )


def build_global_context(communities: list[dict]) -> str:
    blocks = [
        f"[Κοινότητα {c['community_id']} | Τίτλος: {c['title']} | Κόμβοι: {c['size']} | Πηγές: {c['sources']}]\n{c['text']}"
        for c in communities
    ]
    return "[Περιλήψεις Κοινοτήτων (Community Reports)]\n\n" + "\n\n".join(blocks)


def build_vector_context(chunks: list[dict]) -> str:
    blocks = [
        f"[Απόσπασμα {i} | Αρχείο: {c['source']} | Σελίδα: {c['page']} | Ενότητα: {c['section']}]\n{c['text']}"
        for i, c in enumerate(chunks, start=1)
    ]
    return "[Αποσπάσματα Εγγράφων (Vector RAG)]\n\n" + "\n\n".join(blocks)


# =============================================================================
# ΠΛΗΡΗΣ ΚΥΚΛΟΣ ΕΡΩΤΗΣΗΣ -> ΑΠΑΝΤΗΣΗΣ
# =============================================================================
def ask_question(
    query: str,
    mode: str,
    G: nx.DiGraph,
    chroma_client: chromadb.PersistentClient,
    genai_client: genai.Client,
    history: list[tuple[str, str]],
    hops: int = 1,
    top_k: int = 5,
) -> str:
    active_mode = mode
    if mode == "auto":
        decision = route_query(genai_client, query)
        active_mode = decision.mode
        print(f"\n[Auto-Router] -> {active_mode.upper()} ({decision.reason})")

    query_vec = embed_query(genai_client, query)

    triples_to_show: list[dict] = []
    sources_to_show: list[str] = []

    if active_mode == "local":
        res = local_retrieve(G, chroma_client, query_vec, hops=hops, max_chunks=top_k)
        context = build_local_context(res)
        triples_to_show = res["triples"][:8]
        sources_to_show = sorted({f"{c['source']} (σελ. {c['page']})" for c in res["chunks"]})
    elif active_mode == "global":
        comms = global_retrieve(chroma_client, query_vec, top_communities=max(top_k, 6))
        context = build_global_context(comms)
        sources_to_show = [
            f"[{c['community_id']}] {c['title']} ({c['sources']})" for c in comms
        ]
    else:  # vector
        chunks = vector_retrieve(chroma_client, query_vec, top_k=top_k)
        context = build_vector_context(chunks)
        sources_to_show = sorted({f"{c['source']} (σελ. {c['page']})" for c in chunks})

    prompt = (
        f"{format_history(history)}"
        f"=== CONTEXT ({active_mode.upper()}) ===\n{context}\n\n"
        f"=== ΕΡΩΤΗΣΗ ΧΡΗΣΤΗ ===\n{query}"
    )

    answer, used_model = generate_answer(genai_client, prompt)

    print("\n" + "=" * 72)
    print(f"ΑΠΑΝΤΗΣΗ [{active_mode.upper()} | {used_model}]")
    print("=" * 72)
    print(answer)

    if triples_to_show:
        print("\n--- Μονοπάτια Γράφου (Triples) ---")
        for t in triples_to_show:
            print(f"  • ({t['source']}) --[{t['relation']}]--> ({t['target']})")

    if sources_to_show:
        print("\n--- Πηγές ---")
        for s in sources_to_show:
            print(f"  • {s}")
    print("=" * 72)

    return answer


def main():
    parser = argparse.ArgumentParser(
        description="Μάθημα 6: Διαδραστικό GraphRAG Chat με πηγές και μονοπάτια γράφου."
    )
    parser.add_argument("query", nargs="?", default=None, help="Μονή ερώτηση (προαιρετικό).")
    parser.add_argument(
        "--mode",
        choices=["auto", "local", "global", "vector"],
        default="auto",
        help="Τρόπος ανάκτησης (προεπιλογή: auto).",
    )
    parser.add_argument("--hops", type=int, default=1, help="Αριθμός hops για Local Search (1 ή 2).")
    parser.add_argument("--top-k", type=int, default=5, help="Πλήθος chunks/κοινοτήτων context.")
    args = parser.parse_args()

    if not GRAPHML_FILE.exists():
        print(f"Σφάλμα: Δεν βρέθηκε το {GRAPHML_FILE}. Τρέξε πρώτα τα Μαθήματα 3 & 4!")
        return

    G = nx.read_graphml(str(GRAPHML_FILE))
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    genai_client = get_genai_client()
    history: list[tuple[str, str]] = []

    if args.query:
        ask_question(args.query, args.mode, G, chroma_client, genai_client, history, hops=args.hops, top_k=args.top_k)
        return

    print("=== Μάθημα 6: GraphRAG Chat (CLI) ===")
    print(f"Γράφος: {G.number_of_nodes()} κόμβοι, {G.number_of_edges()} ακμές")
    print("Εντολές: 'mode auto|local|global|vector', 'hops 1|2', 'clear', 'exit'\n")

    current_mode = args.mode
    current_hops = args.hops

    while True:
        try:
            user_input = input(f"[{current_mode} | hops={current_hops}] Ερώτηση > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nΈξοδος.")
            break

        if not user_input:
            continue
        low = user_input.lower()
        if low in ("exit", "quit", "q"):
            break
        if low == "clear":
            history.clear()
            print("Καθαρίστηκε το ιστορικό συνομιλίας.\n")
            continue
        if low.startswith("mode "):
            new_mode = low.split(maxsplit=1)[1].strip()
            if new_mode in ("auto", "local", "global", "vector"):
                current_mode = new_mode
                print(f"Αλλαγή mode σε: {current_mode}\n")
            else:
                print("Έγκυρα modes: auto, local, global, vector\n")
            continue
        if low.startswith("hops "):
            try:
                val = int(low.split(maxsplit=1)[1].strip())
                if val in (1, 2):
                    current_hops = val
                    print(f"Αλλαγή hops σε: {current_hops}\n")
                else:
                    print("Επιτρεπτές τιμές: 1 ή 2\n")
            except ValueError:
                print("Χρήση: hops 1 ή hops 2\n")
            continue

        answer = ask_question(
            user_input,
            current_mode,
            G,
            chroma_client,
            genai_client,
            history,
            hops=current_hops,
            top_k=args.top_k,
        )
        history.append((user_input, answer))
        print()


if __name__ == "__main__":
    main()
