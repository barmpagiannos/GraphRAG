import argparse
import json
import os
import random
import re
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import chromadb
import networkx as nx
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from pyvis.network import Network

# =============================================================================
# ΡΥΘΜΙΣΕΙΣ (CONFIG)
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent
GRAPH_DATA_DIR = BASE_DIR / "graph_data"
CHROMA_DIR = BASE_DIR / "chroma_db"

CHUNKS_FILE = GRAPH_DATA_DIR / "chunks.json"
EXTRACTIONS_FILE = GRAPH_DATA_DIR / "extractions.json"
GRAPHML_FILE = GRAPH_DATA_DIR / "knowledge_graph.graphml"
GRAPH_JSON_FILE = GRAPH_DATA_DIR / "knowledge_graph.json"
GRAPH_HTML_FILE = GRAPH_DATA_DIR / "graph.html"

CHUNKS_COLLECTION = "graphrag_chunks"
ENTITIES_COLLECTION = "graphrag_entities"

EMBEDDING_MODEL = "gemini-embedding-001"
EMBED_BATCH_SIZE = 20
API_PACING_SECONDS = 0.5

# Προαιρετικός πίνακας συνωνύμων (κανονικοποιημένα κλειδιά -> ενιαίο κλειδί)
ALIASES: dict[str, str] = {
    "τν": "τεχνητη νοημοσυνη",
    "ai": "τεχνητη νοημοσυνη",
    "artificial intelligence": "τεχνητη νοημοσυνη",
    "llm": "μεγαλα γλωσσικα μοντελα",
    "llms": "μεγαλα γλωσσικα μοντελα",
    "uav": "drones",
    "uavs": "drones",
    "drone": "drones",
}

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


# =============================================================================
# ΒΗΜΑ 1: ENTITY RESOLUTION (ΚΑΝΟΝΙΚΟΠΟΙΗΣΗ & ΣΥΓΧΩΝΕΥΣΗ ΔΙΠΛΟΤΥΠΩΝ)
# =============================================================================
def normalize_key(name: str) -> str:
    """
    Κανονικοποιεί ένα όνομα οντότητας:
    - πεζά, αφαίρεση τόνων (π.χ. 'Τάση' / 'ταση' -> 'ταση')
    - καθαρισμός πολλαπλών κενών και περιττών σημείων στίξης
    - εφαρμογή πίνακα συνωνύμων (ALIASES)
    """
    text = name.strip().lower()
    # Αφαίρεση ελληνικών/λατινικών τόνων (NFD decomposition)
    nfd = unicodedata.normalize("NFD", text)
    no_accents = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    cleaned = re.sub(r"[\s_\-]+", " ", no_accents)
    cleaned = re.sub(r"[^\w\s\.\+\/]", "", cleaned).strip()
    return ALIASES.get(cleaned, cleaned)


def merge_descriptions(descriptions: list[str], max_chars: int = 500) -> str:
    """Συνδυάζει μοναδικές περιγραφές μιας οντότητας/σχέσης χωρίς επαναλήψεις."""
    seen: set[str] = set()
    unique: list[str] = []
    for d in descriptions:
        clean = d.strip()
        key = clean.lower()
        if clean and key not in seen:
            seen.add(key)
            unique.append(clean)
    joined = " | ".join(unique)
    if len(joined) > max_chars:
        joined = joined[: max_chars - 3].rstrip() + "..."
    return joined


def build_knowledge_graph(extractions: list[dict]) -> tuple[nx.DiGraph, dict]:
    """
    Εκτελεί Entity Resolution και κατασκευάζει τον κατευθυνόμενο γράφο γνώσης (NetworkX DiGraph).
    Επιστρέφει (G, graph_dict) για αποθήκευση σε GraphML και JSON.
    """
    entity_surface_counts: dict[str, Counter] = defaultdict(Counter)
    entity_type_counts: dict[str, Counter] = defaultdict(Counter)
    entity_descriptions: dict[str, list[str]] = defaultdict(list)
    entity_chunk_ids: dict[str, set[str]] = defaultdict(set)
    entity_sources: dict[str, set[str]] = defaultdict(set)

    raw_entity_count = 0
    raw_rel_count = 0

    # 1. Συλλογή και συγχώνευση οντοτήτων
    for item in extractions:
        cid = item["chunk_id"]
        src_pdf = item["metadata"]["source"]

        for ent in item.get("entities", []):
            raw_name = (ent.get("name") or "").strip()
            if not raw_name:
                continue
            raw_entity_count += 1
            key = normalize_key(raw_name)
            if not key:
                continue

            entity_surface_counts[key][raw_name] += 1
            entity_type_counts[key][(ent.get("type") or "Έννοια").strip()] += 1
            if ent.get("description"):
                entity_descriptions[key].append(ent["description"])
            entity_chunk_ids[key].add(cid)
            entity_sources[key].add(src_pdf)

    # 2. Συλλογή και συγχώνευση σχέσεων (ακμών)
    edge_relations: dict[tuple[str, str], Counter] = defaultdict(Counter)
    edge_descriptions: dict[tuple[str, str], list[str]] = defaultdict(list)
    edge_weights: dict[tuple[str, str], list[float]] = defaultdict(list)
    edge_chunk_ids: dict[tuple[str, str], set[str]] = defaultdict(set)
    edge_sources: dict[tuple[str, str], set[str]] = defaultdict(set)

    for item in extractions:
        cid = item["chunk_id"]
        src_pdf = item["metadata"]["source"]

        for rel in item.get("relationships", []):
            s_raw = (rel.get("source") or "").strip()
            t_raw = (rel.get("target") or "").strip()
            if not s_raw or not t_raw:
                continue
            raw_rel_count += 1

            s_key = normalize_key(s_raw)
            t_key = normalize_key(t_raw)
            if not s_key or not t_key or s_key == t_key:
                continue

            # Αν μια οντότητα εμφανίστηκε μόνο σε σχέση, την προσθέτουμε στον γράφο
            for k, raw in ((s_key, s_raw), (t_key, t_raw)):
                if k not in entity_surface_counts:
                    entity_surface_counts[k][raw] += 1
                    entity_type_counts[k]["Έννοια"] += 1
                entity_chunk_ids[k].add(cid)
                entity_sources[k].add(src_pdf)

            pair = (s_key, t_key)
            rel_label = (rel.get("relation") or "ΣΧΕΤΙΖΕΤΑΙ_ΜΕ").strip().upper()
            edge_relations[pair][rel_label] += 1
            if rel.get("description"):
                edge_descriptions[pair].append(rel["description"])
            edge_weights[pair].append(float(rel.get("weight", 1.0)))
            edge_chunk_ids[pair].add(cid)
            edge_sources[pair].add(src_pdf)

    # 3. Κατασκευή του NetworkX DiGraph
    G = nx.DiGraph()
    nodes_json: list[dict] = []
    edges_json: list[dict] = []

    for key, name_counter in entity_surface_counts.items():
        canonical_name = name_counter.most_common(1)[0][0]
        canonical_type = entity_type_counts[key].most_common(1)[0][0]
        mentions = sum(name_counter.values())
        description = merge_descriptions(entity_descriptions[key])
        chunk_list = sorted(entity_chunk_ids[key])
        source_list = sorted(entity_sources[key])

        # Στο GraphML επιτρέπονται μόνο απλοί τύποι (str/int/float/bool), όχι λίστες
        G.add_node(
            key,
            name=canonical_name,
            type=canonical_type,
            description=description,
            mentions=mentions,
            sources=" | ".join(source_list),
            chunk_ids=",".join(chunk_list),
        )
        nodes_json.append(
            {
                "id": key,
                "name": canonical_name,
                "type": canonical_type,
                "description": description,
                "mentions": mentions,
                "sources": source_list,
                "chunk_ids": chunk_list,
            }
        )

    for (s_key, t_key), rel_counter in edge_relations.items():
        top_relations = [r for r, _ in rel_counter.most_common(3)]
        relation_str = " / ".join(top_relations)
        avg_weight = round(sum(edge_weights[(s_key, t_key)]) / len(edge_weights[(s_key, t_key)]), 2)
        evidence_count = len(edge_chunk_ids[(s_key, t_key)])
        description = merge_descriptions(edge_descriptions[(s_key, t_key)], max_chars=400)
        chunk_list = sorted(edge_chunk_ids[(s_key, t_key)])
        source_list = sorted(edge_sources[(s_key, t_key)])

        G.add_edge(
            s_key,
            t_key,
            relation=relation_str,
            weight=avg_weight,
            evidence_count=evidence_count,
            description=description,
            sources=" | ".join(source_list),
            chunk_ids=",".join(chunk_list),
        )
        edges_json.append(
            {
                "source": s_key,
                "target": t_key,
                "source_name": G.nodes[s_key]["name"],
                "target_name": G.nodes[t_key]["name"],
                "relation": relation_str,
                "weight": avg_weight,
                "evidence_count": evidence_count,
                "description": description,
                "sources": source_list,
                "chunk_ids": chunk_list,
            }
        )

    # Προσθέτουμε τον βαθμό σύνδεσης (degree) και στα JSON nodes
    for node in nodes_json:
        node["degree"] = int(G.degree(node["id"]))

    stats = {
        "raw_entities": raw_entity_count,
        "resolved_nodes": G.number_of_nodes(),
        "raw_relationships": raw_rel_count,
        "resolved_edges": G.number_of_edges(),
    }
    return G, {"stats": stats, "nodes": nodes_json, "edges": edges_json}


# =============================================================================
# ΒΗΜΑ 2: ΔΙΑΔΡΑΣΤΙΚΗ ΟΠΤΙΚΟΠΟΙΗΣΗ ΜΕ PYVIS (graph.html)
# =============================================================================
def export_pyvis_html(G: nx.DiGraph, output_path: Path) -> None:
    """
    Εξάγει τον γράφο γνώσης σε αυτόνομο, διαδραστικό HTML αρχείο (UTF-8).
    Χρησιμοποιεί cdn_resources='in_line' ώστε να μη χρειάζεται εξωτερικός φάκελος lib/
    και γράφει ρητά με encoding='utf-8' (αποφεύγοντας το bug cp1253 της PyVis στα Windows).
    """
    net = Network(
        height="850px",
        width="100%",
        bgcolor="#111827",
        font_color="#F9FAFB",
        directed=True,
        cdn_resources="in_line",
        select_menu=False,
        filter_menu=False,
    )
    net.set_options(
        """
        {
          "physics": {
            "enabled": true,
            "solver": "barnesHut",
            "barnesHut": {
              "gravitationalConstant": -6000,
              "centralGravity": 0.25,
              "springLength": 140,
              "springConstant": 0.04,
              "damping": 0.12
            },
            "stabilization": {
              "enabled": true,
              "iterations": 150,
              "updateInterval": 25
            }
          },
          "interaction": {
            "hover": true,
            "tooltipDelay": 120,
            "navigationButtons": true,
            "keyboard": true
          }
        }
        """
    )

    for node_id, data in G.nodes(data=True):
        degree = G.degree(node_id)
        node_type = data.get("type", "Έννοια")
        color = TYPE_COLORS.get(node_type, DEFAULT_NODE_COLOR)
        size = 12 + min(degree * 2.5, 34)
        tooltip = (
            f"{data['name']} [{node_type}]\n"
            f"Αναφορές: {data['mentions']} | Συνδέσεις: {degree}\n"
            f"Πηγές: {data['sources']}\n\n"
            f"{data.get('description', '')}"
        )
        net.add_node(
            node_id,
            label=data["name"],
            title=tooltip,
            color=color,
            size=size,
            group=node_type,
        )

    for src, tgt, data in G.edges(data=True):
        rel = data.get("relation", "")
        weight = float(data.get("weight", 1.0))
        tooltip = (
            f"{G.nodes[src]['name']} --[{rel}]--> {G.nodes[tgt]['name']}\n"
            f"Βάρος: {weight} | Τεκμηρίωση σε {data.get('evidence_count', 1)} chunk(s)\n"
            f"{data.get('description', '')}"
        )
        net.add_edge(
            src,
            tgt,
            label=rel,
            title=tooltip,
            width=max(1.0, min(weight / 2.5, 4.5)),
            color="#94A3B8",
            font={"size": 9, "color": "#CBD5E1", "strokeWidth": 0},
        )

    html = net.generate_html(notebook=False)
    output_path.write_text(html, encoding="utf-8")


# =============================================================================
# ΒΗΜΑ 3: EMBEDDINGS & ΑΠΟΘΗΚΕΥΣΗ ΣΕ CHROMADB (CHUNKS + ENTITIES)
# =============================================================================
def embed_texts_with_retry(
    client: genai.Client,
    texts: list[str],
    max_retries: int = 5,
    base_delay: float = 2.0,
) -> list[list[float]]:
    """Υπολογίζει embeddings σε batch με εκθετική οπισθοχώρηση σε σφάλματα 429/503."""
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
    raise RuntimeError("Αποτυχία δημιουργίας embeddings.")


def index_collection(
    chroma_client: chromadb.PersistentClient,
    genai_client: genai.Client,
    collection_name: str,
    records: list[dict],
    reset: bool = False,
) -> None:
    """Αποθηκεύει εγγραφές {id, text, metadata} σε συλλογή ChromaDB με checkpointing."""
    if reset:
        try:
            chroma_client.delete_collection(collection_name)
        except Exception:
            pass

    collection = chroma_client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    existing_ids = set(collection.get(include=[])["ids"])
    pending = [r for r in records if r["id"] not in existing_ids]

    print(
        f"  Συλλογή '{collection_name}': σύνολο {len(records)} | "
        f"ήδη στη βάση {len(existing_ids)} | προς embedding {len(pending)}"
    )

    if not pending:
        return

    total_batches = (len(pending) + EMBED_BATCH_SIZE - 1) // EMBED_BATCH_SIZE
    for i in range(0, len(pending), EMBED_BATCH_SIZE):
        batch = pending[i : i + EMBED_BATCH_SIZE]
        b_num = (i // EMBED_BATCH_SIZE) + 1
        texts = [item["text"] for item in batch]

        vectors = embed_texts_with_retry(genai_client, texts)
        collection.upsert(
            ids=[item["id"] for item in batch],
            documents=texts,
            embeddings=vectors,
            metadatas=[item["metadata"] for item in batch],
        )
        print(f"    [Batch {b_num:02d}/{total_batches:02d}] Αποθηκεύτηκαν {len(batch)} εγγραφές.")
        if b_num < total_batches:
            time.sleep(API_PACING_SECONDS)


def build_vector_db(chunks: list[dict], graph_dict: dict, reset: bool = False) -> None:
    """Χτίζει τις δύο συλλογές της ChromaDB: graphrag_chunks & graphrag_entities."""
    load_dotenv(BASE_DIR / ".env")
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your_api_key_here":
        raise RuntimeError("Βάλε πρώτα το πραγματικό σου GEMINI_API_KEY στο αρχείο .env!")

    genai_client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(api_version="v1beta"),
    )
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    # 1. Προετοιμασία εγγραφών για chunks
    chunk_records = [
        {
            "id": ch["chunk_id"],
            "text": ch["text"],
            "metadata": {
                "chunk_id": ch["chunk_id"],
                "source": ch["metadata"]["source"],
                "page": int(ch["metadata"]["page"]),
                "section": ch["metadata"]["section"],
                "content_type": ch["metadata"]["content_type"],
            },
        }
        for ch in chunks
    ]

    # 2. Προετοιμασία εγγραφών για οντότητες του γράφου
    entity_records = [
        {
            "id": node["id"],
            "text": f"{node['name']} ({node['type']}): {node['description'] or node['name']}",
            "metadata": {
                "entity_id": node["id"],
                "name": node["name"],
                "type": node["type"],
                "mentions": int(node["mentions"]),
                "degree": int(node["degree"]),
                "sources": " | ".join(node["sources"]),
                "chunk_ids": ",".join(node["chunk_ids"]),
            },
        }
        for node in graph_dict["nodes"]
    ]

    index_collection(chroma_client, genai_client, CHUNKS_COLLECTION, chunk_records, reset=reset)
    index_collection(chroma_client, genai_client, ENTITIES_COLLECTION, entity_records, reset=reset)


# =============================================================================
# ΚΥΡΙΟ ΠΡΟΓΡΑΜΜΑ
# =============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Μάθημα 3: Entity Resolution, Knowledge Graph (NetworkX + PyVis) και Vector DB (ChromaDB)."
    )
    parser.add_argument(
        "--graph-only",
        action="store_true",
        help="Φτιάχνει μόνο τον γράφο (GraphML, JSON, graph.html) χωρίς κλήσεις Embeddings API.",
    )
    parser.add_argument(
        "--reset-db",
        action="store_true",
        help="Διαγράφει και ξαναχτίζει από την αρχή τις συλλογές της ChromaDB.",
    )
    args = parser.parse_args()

    if not CHUNKS_FILE.exists() or not EXTRACTIONS_FILE.exists():
        print("Σφάλμα: Λείπουν τα graph_data/chunks.json ή extractions.json. Τρέξε πρώτα το 02_chunk_and_extract.py!")
        return

    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    extractions = json.loads(EXTRACTIONS_FILE.read_text(encoding="utf-8"))

    # 1. Entity Resolution & Knowledge Graph
    print("=== Βήμα 1: Entity Resolution & Κατασκευή Γράφου (NetworkX) ===")
    G, graph_dict = build_knowledge_graph(extractions)
    stats = graph_dict["stats"]

    nx.write_graphml(G, str(GRAPHML_FILE))
    GRAPH_JSON_FILE.write_text(json.dumps(graph_dict, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"  Οντότητες: {stats['raw_entities']} ακατέργαστες -> {stats['resolved_nodes']} μοναδικοί κόμβοι"
    )
    print(
        f"  Σχέσεις:   {stats['raw_relationships']} ακατέργαστες -> {stats['resolved_edges']} μοναδικές ακμές"
    )
    print(f"  Αποθηκεύτηκαν: {GRAPHML_FILE.name} & {GRAPH_JSON_FILE.name}")

    # Εμφάνιση των 10 πιο συνδεδεμένων κόμβων (hubs)
    top_hubs = sorted(G.degree(), key=lambda x: x[1], reverse=True)[:10]
    print("\n  Top-10 πιο συνδεδεμένες οντότητες (hubs):")
    for node_id, deg in top_hubs:
        ndata = G.nodes[node_id]
        print(f"    - {ndata['name']} [{ndata['type']}] (συνδέσεις={deg}, αναφορές={ndata['mentions']})")

    # 2. Διαδραστική οπτικοποίηση με PyVis
    print("\n=== Βήμα 2: Οπτικοποίηση Γράφου (PyVis -> graph.html) ===")
    export_pyvis_html(G, GRAPH_HTML_FILE)
    print(f"  Δημιουργήθηκε: {GRAPH_HTML_FILE}")
    print("  (Άνοιξέ το με διπλό κλικ στον browser για να εξερευνήσεις τον γράφο!)")

    if args.graph_only:
        print("\nΟλοκληρώθηκε (--graph-only). Για να χτίσεις και τα embeddings στη ChromaDB, τρέξε χωρίς --graph-only.")
        return

    # 3. Embeddings & ChromaDB
    print(f"\n=== Βήμα 3: Embeddings ({EMBEDDING_MODEL}) & ChromaDB ===")
    build_vector_db(chunks, graph_dict, reset=args.reset_db)
    print(f"\nΟλοκληρώθηκε! Η ChromaDB αποθηκεύτηκε στον φάκελο {CHROMA_DIR}")


if __name__ == "__main__":
    main()
