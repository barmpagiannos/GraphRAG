import json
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
from pyvis.network import Network

# =============================================================================
# ΡΥΘΜΙΣΕΙΣ (CONFIG)
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent
DOCUMENTS_DIR = BASE_DIR / "documents"
GRAPH_DATA_DIR = BASE_DIR / "graph_data"
CHROMA_DIR = BASE_DIR / "chroma_db"

GRAPHML_FILE = GRAPH_DATA_DIR / "knowledge_graph.graphml"
COMMUNITIES_FILE = GRAPH_DATA_DIR / "communities.json"

CHUNKS_COLLECTION = "graphrag_chunks"
ENTITIES_COLLECTION = "graphrag_entities"
COMMUNITIES_COLLECTION = "graphrag_communities"

EMBEDDING_MODEL = "gemini-embedding-001"
CHAT_MODELS = ["gemini-2.5-flash", "gemini-2.5-flash-lite"]
ROUTER_MODELS = ["gemini-2.5-flash-lite", "gemini-2.5-flash"]

MAX_HISTORY_TURNS = 4

TYPE_COLORS: dict[str, str] = {
    "Έννοια": "#4A90E2",
    "Τεχνολογία": "#50E3C2",
    "Εργαλείο": "#38B2AC",
    "Αλγόριθμος": "#9B51E0",
    "Συσκευή": "#F5A623",
    "Στοιχείο κυκλώματος": "#E67E22",
    "Στοιχείο": "#E67E22",
    "Μέτρηση": "#E74C3C",
    "Μονάδα μέτρησης": "#C0392B",
    "Πρόσωπο": "#2ECC71",
    "Οργανισμός": "#27AE60",
    "Νόμος": "#8E44AD",
    "Υποδομή": "#7F8C8D",
}
DEFAULT_NODE_COLOR = "#95A5A6"
HIGHLIGHT_COLOR = "#FBBF24"  # Χρυσό/Κεχριμπαρί για τους κόμβους της τελευταίας απάντησης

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
# PYDANTIC ROUTER SCHEMA
# =============================================================================
class RouteDecision(BaseModel):
    mode: Literal["local", "global"] = Field(
        description="'local' για στοχευμένες ερωτήσεις για συγκεκριμένες έννοιες/σχέσεις, "
        "'global' για ευρείες ερωτήσεις σύνθεσης σε όλη τη βιβλιοθήκη εγγράφων."
    )
    reason: str = Field(description="Σύντομη αιτιολόγηση (1 πρόταση στα Ελληνικά)")


# =============================================================================
# ΦΟΡΤΩΣΗ ΠΟΡΩΝ (GRAPH, CHROMADB, COMMUNITIES, GEMINI)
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


def get_chroma_client() -> chromadb.PersistentClient:
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def load_graph() -> nx.DiGraph:
    if not GRAPHML_FILE.exists():
        raise FileNotFoundError(
            f"Δεν βρέθηκε το {GRAPHML_FILE}. Τρέξε πρώτα τα Μαθήματα 2, 3 και 4!"
        )
    return nx.read_graphml(str(GRAPHML_FILE))


def load_communities() -> list[dict]:
    if not COMMUNITIES_FILE.exists():
        return []
    return json.loads(COMMUNITIES_FILE.read_text(encoding="utf-8"))


def list_documents() -> list[str]:
    if not DOCUMENTS_DIR.exists():
        return []
    return sorted(p.name for p in DOCUMENTS_DIR.glob("*.pdf"))


def get_system_stats(G: nx.DiGraph, chroma_client: chromadb.PersistentClient) -> dict:
    counts = {}
    for col_name in (CHUNKS_COLLECTION, ENTITIES_COLLECTION, COMMUNITIES_COLLECTION):
        try:
            counts[col_name] = chroma_client.get_collection(col_name).count()
        except Exception:
            counts[col_name] = 0
    return {
        "pdfs": len(list_documents()),
        "nodes": G.number_of_nodes(),
        "edges": G.number_of_edges(),
        "chunks": counts[CHUNKS_COLLECTION],
        "entities_indexed": counts[ENTITIES_COLLECTION],
        "communities": counts[COMMUNITIES_COLLECTION],
    }


# =============================================================================
# GEMINI HELPERS (EMBEDDING, ROUTER, GENERATION)
# =============================================================================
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
                    time.sleep(2.0 * (2**attempt) + random.uniform(0.2, 0.8))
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

    highlighted_ids = list(seed_ids)
    context_ids = list(visited)
    return {
        "seed_entities": seed_entities,
        "triples": top_triples,
        "chunks": chunks,
        "highlighted_ids": highlighted_ids,
        "context_ids": context_ids,
    }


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
                "top_entities": meta.get("top_entities", ""),
                "text": doc,
            }
        )
    return items


# =============================================================================
# ΠΛΗΡΗΣ ΑΠΑΝΤΗΣΗ GRAPHRAG
# =============================================================================
def _format_history(history: list[tuple[str, str]]) -> str:
    if not history:
        return ""
    lines = ["=== ΠΡΟΗΓΟΥΜΕΝΗ ΣΥΝΟΜΙΛΙΑ ==="]
    for q, a in history[-MAX_HISTORY_TURNS:]:
        lines.append(f"Χρήστης: {q}\nΒοηθός: {a[:500]}")
    return "\n".join(lines) + "\n\n"


def ask_graphrag(
    query: str,
    mode: str,
    G: nx.DiGraph,
    chroma_client: chromadb.PersistentClient,
    genai_client: genai.Client,
    communities_catalog: list[dict],
    history: list[tuple[str, str]] | None = None,
    hops: int = 1,
    top_k: int = 5,
    query_vec: list[float] | None = None,
) -> dict:
    """Εκτελεί ανάκτηση + σύνθεση απάντησης και επιστρέφει πλούσιο dict για το UI."""
    router_reason = ""
    effective_mode = mode

    if mode == "auto":
        decision = route_query(genai_client, query)
        effective_mode = decision.mode
        router_reason = decision.reason

    vec = query_vec if query_vec is not None else embed_query(genai_client, query)

    seed_entities: list[dict] = []
    triples: list[dict] = []
    chunks: list[dict] = []
    communities: list[dict] = []
    sources: list[str] = []
    highlighted_ids: list[str] = []
    context_ids: list[str] = []

    if effective_mode == "local":
        res = local_retrieve(G, chroma_client, vec, hops=hops, max_chunks=top_k)
        seed_entities = res["seed_entities"]
        triples = res["triples"]
        chunks = res["chunks"]
        highlighted_ids = res["highlighted_ids"]
        context_ids = res["context_ids"]
        sources = sorted({f"{c['source']} (σελ. {c['page']})" for c in chunks})

        ent_block = "\n".join(
            f"- {e['name']} [{e['type']}]: {e['description']}" for e in seed_entities
        )
        rel_block = "\n".join(
            f"- ({t['source']}) --[{t['relation']}]--> ({t['target']}): {t['description']}"
            for t in triples
        )
        chunk_block = "\n\n".join(
            f"[Απόσπασμα {i} | Αρχείο: {c['source']} | Σελίδα: {c['page']} | Ενότητα: {c['section']}]\n{c['text']}"
            for i, c in enumerate(chunks, start=1)
        )
        context = (
            f"[Οντότητες Γράφου]\n{ent_block or '(καμία)'}\n\n"
            f"[Σχέσεις / Triples Γράφου]\n{rel_block or '(καμία)'}\n\n"
            f"[Αποσπάσματα Εγγράφων]\n{chunk_block or '(κανένα)'}"
        )
    elif effective_mode == "global":
        communities = global_retrieve(chroma_client, vec, top_communities=max(top_k, 6))
        sources = [f"[{c['community_id']}] {c['title']} ({c['sources']})" for c in communities]
        comm_lookup = {c["community_id"]: c for c in communities_catalog}
        hl_set: set[str] = set()
        for c in communities[:2]:
            cat = comm_lookup.get(c["community_id"])
            if cat:
                hl_set.update(cat.get("node_ids", [])[:15])
        highlighted_ids = sorted(hl_set)
        context_ids = list(highlighted_ids)

        blocks = [
            f"[Κοινότητα {c['community_id']} | Τίτλος: {c['title']} | Κόμβοι: {c['size']} | Πηγές: {c['sources']}]\n{c['text']}"
            for c in communities
        ]
        context = "[Περιλήψεις Κοινοτήτων (Community Reports)]\n\n" + "\n\n".join(blocks)
    else:  # vector
        chunks = vector_retrieve(chroma_client, vec, top_k=top_k)
        sources = sorted({f"{c['source']} (σελ. {c['page']})" for c in chunks})
        blocks = [
            f"[Απόσπασμα {i} | Αρχείο: {c['source']} | Σελίδα: {c['page']} | Ενότητα: {c['section']}]\n{c['text']}"
            for i, c in enumerate(chunks, start=1)
        ]
        context = "[Αποσπάσματα Εγγράφων (Vector RAG)]\n\n" + "\n\n".join(blocks)

    prompt = (
        f"{_format_history(history or [])}"
        f"=== CONTEXT ({effective_mode.upper()}) ===\n{context}\n\n"
        f"=== ΕΡΩΤΗΣΗ ΧΡΗΣΤΗ ===\n{query}"
    )

    answer, model_used = generate_answer(genai_client, prompt)

    return {
        "answer": answer,
        "effective_mode": effective_mode,
        "router_reason": router_reason,
        "model_used": model_used,
        "seed_entities": seed_entities,
        "triples": triples,
        "chunks": chunks,
        "communities": communities,
        "sources": sources,
        "highlighted_ids": highlighted_ids,
        "context_ids": context_ids,
    }


# =============================================================================
# ΔΙΑΔΡΑΣΤΙΚΟΣ PYVIS ΓΡΑΦΟΣ ΜΕ HIGHLIGHTING (INLINE UTF-8)
# =============================================================================
def render_pyvis_html(
    G: nx.DiGraph,
    highlighted_ids: list[str] | None = None,
    context_ids: list[str] | None = None,
    full_graph: bool = False,
    height_px: int = 640,
) -> str:
    """
    Παράγει αυτόνομη HTML (cdn_resources='in_line', UTF-8) για ενσωμάτωση στο Streamlit.
    Φωτίζει με χρυσό (#FBBF24) τους κόμβους της τελευταίας απάντησης.
    """
    hl_set = set(highlighted_ids or [])
    ctx_set = set(context_ids or []) | hl_set

    if full_graph or not ctx_set:
        subG = G
    else:
        valid_nodes = [n for n in ctx_set if n in G]
        subG = G.subgraph(valid_nodes) if valid_nodes else G

    net = Network(
        height=f"{height_px}px",
        width="100%",
        bgcolor="#0F172A",
        font_color="#F8FAFC",
        directed=True,
        cdn_resources="in_line",
        select_menu=False,
        filter_menu=False,
    )
    iterations = 120 if subG.number_of_nodes() > 100 else 80
    net.set_options(
        f"""
        {{
          "physics": {{
            "enabled": true,
            "solver": "barnesHut",
            "barnesHut": {{
              "gravitationalConstant": -5000,
              "centralGravity": 0.3,
              "springLength": 130,
              "springConstant": 0.04,
              "damping": 0.14
            }},
            "stabilization": {{
              "enabled": true,
              "iterations": {iterations},
              "updateInterval": 25
            }}
          }},
          "interaction": {{
            "hover": true,
            "tooltipDelay": 100,
            "navigationButtons": true,
            "keyboard": true
          }}
        }}
        """
    )

    for node_id, data in subG.nodes(data=True):
        degree = subG.degree(node_id)
        node_type = data.get("type", "Έννοια")
        is_hl = node_id in hl_set

        color = HIGHLIGHT_COLOR if is_hl else TYPE_COLORS.get(node_type, DEFAULT_NODE_COLOR)
        size = (24 + min(degree * 2.5, 22)) if is_hl else (12 + min(degree * 2.0, 26))
        badge = "★ ΧΡΗΣΙΜΟΠΟΙΗΘΗΚΕ ΣΤΗΝ ΑΠΑΝΤΗΣΗ\n" if is_hl else ""
        tooltip = (
            f"{badge}{data.get('name', node_id)} [{node_type}]\n"
            f"Αναφορές: {data.get('mentions', 1)} | Συνδέσεις: {degree}\n"
            f"Πηγές: {data.get('sources', '')}\n\n"
            f"{data.get('description', '')}"
        )
        net.add_node(
            node_id,
            label=data.get("name", node_id),
            title=tooltip,
            color={"background": color, "border": "#FFFFFF" if is_hl else color},
            borderWidth=3 if is_hl else 1,
            size=size,
        )

    for src, tgt, data in subG.edges(data=True):
        rel = data.get("relation", "")
        weight = float(data.get("weight", 1.0))
        touches_hl = (src in hl_set) or (tgt in hl_set)
        tooltip = (
            f"{subG.nodes[src].get('name', src)} --[{rel}]--> {subG.nodes[tgt].get('name', tgt)}\n"
            f"Βάρος: {weight} | Τεκμηρίωση: {data.get('evidence_count', 1)} chunk(s)\n"
            f"{data.get('description', '')}"
        )
        net.add_edge(
            src,
            tgt,
            label=rel,
            title=tooltip,
            width=3.0 if touches_hl else max(1.0, min(weight / 3.0, 3.0)),
            color="#FBBF24" if touches_hl else "#64748B",
            font={"size": 9, "color": "#E2E8F0", "strokeWidth": 0},
        )

    return net.generate_html(notebook=False)
