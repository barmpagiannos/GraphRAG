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
ROUTER_MODELS = ["gemini-2.5-flash-lite", "gemini-2.5-flash"]


# =============================================================================
# AUTO-ROUTER SCHEMA (LOCAL vs GLOBAL)
# =============================================================================
class RouteDecision(BaseModel):
    mode: Literal["local", "global"] = Field(
        description="'local' για στοχευμένες ερωτήσεις για συγκεκριμένες έννοιες/σχέσεις, "
        "'global' για ευρείες ερωτήσεις σύνθεσης σε όλη τη βιβλιοθήκη εγγράφων."
    )
    reason: str = Field(description="Σύντομη αιτιολόγηση (1 πρόταση στα Ελληνικά)")


# =============================================================================
# ΒΟΗΘΗΤΙΚΕΣ ΣΥΝΑΡΤΗΣΕΙΣ API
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
    """Κωδικοποιεί την ερώτηση με task_type='RETRIEVAL_QUERY' (ασύμμετρη αναζήτηση)."""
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
                wait = 1.5 * (2**attempt) + random.uniform(0.2, 0.8)
                time.sleep(wait)
            else:
                raise
    raise RuntimeError("Αποτυχία δημιουργίας query embedding.")


def route_query(client: genai.Client, query: str) -> RouteDecision:
    """Αποφασίζει αυτόματα αν μια ερώτηση ταιριάζει καλύτερα σε Local ή Global Search."""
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


# =============================================================================
# 1. ΚΛΑΣΙΚΗ VECTOR RAG (BASELINE)
# =============================================================================
def vector_rag_retrieve(
    chroma_client: chromadb.PersistentClient,
    query_vec: list[float],
    top_k: int = 4,
) -> list[dict]:
    """Ανακτά απευθείας τα top-K chunks βάσει cosine similarity (σκέτη RAG)."""
    col = chroma_client.get_collection(CHUNKS_COLLECTION)
    res = col.query(
        query_embeddings=[query_vec],
        n_results=min(top_k, col.count()),
        include=["documents", "metadatas", "distances"],
    )

    items: list[dict] = []
    ids = res["ids"][0]
    docs = res["documents"][0]
    metas = res["metadatas"][0]
    dists = res["distances"][0]

    for cid, doc, meta, dist in zip(ids, docs, metas, dists):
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


# =============================================================================
# 2. GRAPHRAG LOCAL SEARCH (ENTITIES -> GRAPH TRAVERSAL -> CHUNKS)
# =============================================================================
def local_graph_retrieve(
    G: nx.DiGraph,
    chroma_client: chromadb.PersistentClient,
    query_vec: list[float],
    top_entities: int = 5,
    hops: int = 1,
    max_edges: int = 15,
    max_chunks: int = 5,
) -> dict:
    """
    Local Search:
    1. Βρίσκει τις πιο σχετικές seed οντότητες μέσω ChromaDB (graphrag_entities).
    2. Διασχίζει τον γράφο NetworkX (1-hop ή 2-hop) συλλέγοντας γείτονες & ακμές.
    3. Ανακτά τα πρωτότυπα chunks που τεκμηριώνουν αυτές τις οντότητες/σχέσεις.
    """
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

    for eid, meta, dist in zip(res["ids"][0], res["metadatas"][0], res["distances"][0]):
        if eid not in G:
            continue
        sim = round(1.0 - float(dist), 4)
        seed_ids.add(eid)
        seed_entities.append(
            {
                "id": eid,
                "name": G.nodes[eid].get("name", eid),
                "type": G.nodes[eid].get("type", "Έννοια"),
                "description": G.nodes[eid].get("description", ""),
                "similarity": sim,
                "degree": int(G.degree(eid)),
            }
        )
        for cid in (G.nodes[eid].get("chunk_ids") or "").split(","):
            if cid.strip():
                chunk_votes[cid.strip()] += 2  # Μεγαλύτερο βάρος στα chunks των seed οντοτήτων

    # Διάσχιση γράφου (BFS σε κατευθυνόμενο γράφο, κοιτώντας και εισερχόμενες & εξερχόμενες ακμές)
    visited = set(seed_ids)
    frontier = set(seed_ids)
    for _ in range(max(1, hops)):
        next_frontier: set[str] = set()
        for node in frontier:
            neighbors = set(G.successors(node)) | set(G.predecessors(node))
            next_frontier.update(neighbors - visited)
        visited.update(next_frontier)
        frontier = next_frontier

    # Συλλογή ακμών που συνδέουν κόμβους της γειτονιάς (προτεραιότητα σε όσες αγγίζουν seed κόμβους)
    triples: list[dict] = []
    seen_edges: set[tuple[str, str]] = set()
    for u, v, data in G.subgraph(visited).edges(data=True):
        if (u, v) in seen_edges:
            continue
        seen_edges.add((u, v))
        touches_seed = int(u in seed_ids) + int(v in seed_ids)
        if touches_seed == 0:
            continue
        triples.append(
            {
                "source_id": u,
                "target_id": v,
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

    # Ανάκτηση των πρωτότυπων chunks από τη ChromaDB
    ranked_chunk_ids = [cid for cid, _ in chunk_votes.most_common(max_chunks)]
    retrieved_chunks: list[dict] = []
    if ranked_chunk_ids:
        got = chunk_col.get(ids=ranked_chunk_ids, include=["documents", "metadatas"])
        doc_map = dict(zip(got["ids"], zip(got["documents"], got["metadatas"])))
        for cid in ranked_chunk_ids:
            if cid in doc_map:
                doc, meta = doc_map[cid]
                retrieved_chunks.append(
                    {
                        "chunk_id": cid,
                        "graph_votes": chunk_votes[cid],
                        "source": meta.get("source", ""),
                        "page": meta.get("page", 0),
                        "section": meta.get("section", ""),
                        "text": doc,
                    }
                )

    neighbor_ids = sorted(visited - seed_ids)
    return {
        "seed_entities": seed_entities,
        "neighbor_count": len(neighbor_ids),
        "triples": top_triples,
        "chunks": retrieved_chunks,
    }


# =============================================================================
# 3. GRAPHRAG GLOBAL SEARCH (COMMUNITY REPORTS)
# =============================================================================
def global_graph_retrieve(
    chroma_client: chromadb.PersistentClient,
    query_vec: list[float],
    top_communities: int = 5,
) -> list[dict]:
    """Ανακτά τις πιο σχετικές περιλήψεις κοινοτήτων (Community Reports) για ολιστικές ερωτήσεις."""
    col = chroma_client.get_collection(COMMUNITIES_COLLECTION)
    res = col.query(
        query_embeddings=[query_vec],
        n_results=min(top_communities, col.count()),
        include=["documents", "metadatas", "distances"],
    )

    items: list[dict] = []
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
                "top_entities": meta.get("top_entities", ""),
                "text": doc,
            }
        )
    return items


# =============================================================================
# ΕΚΤΥΠΩΣΗ ΑΠΟΤΕΛΕΣΜΑΤΩΝ
# =============================================================================
def print_vector_results(items: list[dict]) -> None:
    print("\n" + "=" * 72)
    print("1) ΚΛΑΣΙΚΗ VECTOR RAG (top chunks από graphrag_chunks)")
    print("=" * 72)
    for i, item in enumerate(items, start=1):
        preview = item["text"].replace("\n", " ")[:180]
        print(
            f"  {i}. [sim={item['similarity']:.3f}] {item['source']} (σελ. {item['page']} | {item['section']})"
        )
        print(f"     {preview}...")


def print_local_results(res: dict) -> None:
    print("\n" + "=" * 72)
    print("2) GRAPHRAG LOCAL SEARCH (οντότητες -> γράφος -> τεκμηριωμένα chunks)")
    print("=" * 72)
    print("  [Seed Οντότητες]:")
    for e in res["seed_entities"]:
        print(f"    - {e['name']} [{e['type']}] (sim={e['similarity']:.3f}, συνδέσεις={e['degree']})")

    print(f"\n  [Σχέσεις / Triples στον γράφο] (εμφάνιση {len(res['triples'])}, γείτονες={res['neighbor_count']}):")
    for t in res["triples"][:10]:
        print(f"    - ({t['source']}) --[{t['relation']} | w={t['weight']}]--> ({t['target']})")

    print(f"\n  [Ανακτημένα Chunks μέσω γράφου] ({len(res['chunks'])}):")
    for i, ch in enumerate(res["chunks"], start=1):
        preview = ch["text"].replace("\n", " ")[:160]
        print(
            f"    {i}. [votes={ch['graph_votes']}] {ch['source']} (σελ. {ch['page']} | {ch['section']})"
        )
        print(f"       {preview}...")


def print_global_results(items: list[dict]) -> None:
    print("\n" + "=" * 72)
    print("3) GRAPHRAG GLOBAL SEARCH (Community Reports από graphrag_communities)")
    print("=" * 72)
    for i, c in enumerate(items, start=1):
        first_lines = " | ".join(line.strip() for line in c["text"].splitlines()[1:3])[:220]
        print(
            f"  {i}. [{c['community_id']}] {c['title']} "
            f"(sim={c['similarity']:.3f}, κόμβοι={c['size']}, rating={c['rating']})"
        )
        print(f"     Πηγές: {c['sources']}")
        print(f"     {first_lines}...")


def run_query(
    query: str,
    mode: str,
    G: nx.DiGraph,
    chroma_client: chromadb.PersistentClient,
    genai_client: genai.Client,
    hops: int = 1,
    top_k: int = 4,
) -> None:
    query_vec = embed_query(genai_client, query)

    if mode == "auto":
        decision = route_query(genai_client, query)
        print(f"\n[Auto-Router] Επιλογή: {decision.mode.upper()} — {decision.reason}")
        mode = decision.mode

    if mode == "compare":
        decision = route_query(genai_client, query)
        print(f"\n[Auto-Router σύσταση]: {decision.mode.upper()} — {decision.reason}")
        print_vector_results(vector_rag_retrieve(chroma_client, query_vec, top_k=top_k))
        print_local_results(local_graph_retrieve(G, chroma_client, query_vec, hops=hops, max_chunks=top_k))
        print_global_results(global_graph_retrieve(chroma_client, query_vec, top_communities=top_k))
    elif mode == "vector":
        print_vector_results(vector_rag_retrieve(chroma_client, query_vec, top_k=top_k))
    elif mode == "local":
        print_local_results(local_graph_retrieve(G, chroma_client, query_vec, hops=hops, max_chunks=top_k))
    elif mode == "global":
        print_global_results(global_graph_retrieve(chroma_client, query_vec, top_communities=top_k))


# =============================================================================
# ΚΥΡΙΟ ΠΡΟΓΡΑΜΜΑ
# =============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Μάθημα 5: Σύγκριση ανάκτησης Vector RAG vs Graph Local vs Graph Global."
    )
    parser.add_argument("query", nargs="?", default=None, help="Η ερώτηση προς αναζήτηση (προαιρετικό).")
    parser.add_argument(
        "--mode",
        choices=["compare", "vector", "local", "global", "auto"],
        default="compare",
        help="Μέθοδος ανάκτησης (προεπιλογή: compare).",
    )
    parser.add_argument("--hops", type=int, default=1, help="Αριθμός hops στον γράφο για Local Search (1 ή 2).")
    parser.add_argument("--top-k", type=int, default=4, help="Πλήθος αποτελεσμάτων (προεπιλογή: 4).")
    args = parser.parse_args()

    if not GRAPHML_FILE.exists():
        print(f"Σφάλμα: Δεν βρέθηκε το {GRAPHML_FILE}. Τρέξε πρώτα τα Μαθήματα 3 & 4!")
        return

    G = nx.read_graphml(str(GRAPHML_FILE))
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    genai_client = get_genai_client()

    if args.query:
        run_query(args.query, args.mode, G, chroma_client, genai_client, hops=args.hops, top_k=args.top_k)
        return

    # Διαδραστική λειτουργία (REPL)
    print("=== Μάθημα 5: GraphRAG Retrieval Tester ===")
    print(f"Γράφος: {G.number_of_nodes()} κόμβοι, {G.number_of_edges()} ακμές | Mode: {args.mode}")
    print("Γράψε ερώτηση (ή 'mode local/global/vector/auto/compare', 'exit' για έξοδο).\n")

    current_mode = args.mode
    while True:
        try:
            user_input = input(f"[{current_mode}] Ερώτηση > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nΈξοδος.")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit", "q"):
            break
        if user_input.lower().startswith("mode "):
            new_mode = user_input.split(maxsplit=1)[1].strip().lower()
            if new_mode in ("compare", "vector", "local", "global", "auto"):
                current_mode = new_mode
                print(f"Αλλαγή mode σε: {current_mode}\n")
            else:
                print("Έγκυρα modes: compare, vector, local, global, auto\n")
            continue

        run_query(user_input, current_mode, G, chroma_client, genai_client, hops=args.hops, top_k=args.top_k)
        print()


if __name__ == "__main__":
    main()
