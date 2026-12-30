import streamlit as st
import streamlit.components.v1 as components

import graphrag_engine as eng

# =============================================================================
# ΡΥΘΜΙΣΗ ΣΕΛΙΔΑΣ STREAMLIT
# =============================================================================
st.set_page_config(
    page_title="GraphRAG Studio",
    page_icon="🕸️",
    layout="wide",
)


@st.cache_resource
def init_resources():
    G = eng.load_graph()
    chroma_client = eng.get_chroma_client()
    genai_client = eng.get_genai_client()
    communities = eng.load_communities()
    return G, chroma_client, genai_client, communities


def init_session_state():
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "history" not in st.session_state:
        st.session_state.history = []
    if "last_highlighted_ids" not in st.session_state:
        st.session_state.last_highlighted_ids = []
    if "last_context_ids" not in st.session_state:
        st.session_state.last_context_ids = []
    if "last_question" not in st.session_state:
        st.session_state.last_question = ""


def render_evidence(res: dict):
    """Εμφανίζει πηγές και μονοπάτια γράφου μέσα σε καθαρά expanders."""
    if res.get("triples"):
        with st.expander(f"🔗 Μονοπάτια Γράφου / Triples ({len(res['triples'])})"):
            for t in res["triples"][:10]:
                st.markdown(
                    f"- **{t['source']}** `—[{t['relation']}]→` **{t['target']}** *(w={t['weight']})*"
                )

    if res.get("sources"):
        with st.expander(f"📚 Πηγές ({len(res['sources'])})"):
            for s in res["sources"]:
                st.markdown(f"- {s}")


def main():
    init_session_state()

    try:
        G, chroma_client, genai_client, communities = init_resources()
    except Exception as exc:
        st.error(f"Σφάλμα αρχικοποίησης GraphRAG: {exc}")
        st.info("Βεβαιώσου ότι έχεις τρέξει τα Μαθήματα 2, 3 και 4 και ότι υπάρχει έγκυρο GEMINI_API_KEY στο .env.")
        return

    stats = eng.get_system_stats(G, chroma_client)

    # =========================================================================
    # SIDEBAR (ΡΥΘΜΙΣΕΙΣ & ΣΤΑΤΙΣΤΙΚΑ)
    # =========================================================================
    with st.sidebar:
        st.title("🕸️ GraphRAG")
        st.caption("Τοπικός Γράφος (NetworkX) + ChromaDB + Gemini API")

        mode_label = st.radio(
            "Λειτουργία Ανάκτησης (Mode)",
            options=[
                "Auto (Router)",
                "Graph Local",
                "Graph Global",
                "Vector RAG",
                "Σύγκριση (3-way)",
            ],
            index=0,
        )
        mode_map = {
            "Auto (Router)": "auto",
            "Graph Local": "local",
            "Graph Global": "global",
            "Vector RAG": "vector",
            "Σύγκριση (3-way)": "compare",
        }
        selected_mode = mode_map[mode_label]

        hops = st.slider("Hops στον γράφο (Local Search)", min_value=1, max_value=2, value=1)
        top_k = st.slider("Πλήθος chunks / κοινοτήτων (Top-K)", min_value=3, max_value=8, value=5)

        if st.button("🗑️ Καθαρισμός συνομιλίας", use_container_width=True):
            st.session_state.messages = []
            st.session_state.history = []
            st.session_state.last_highlighted_ids = []
            st.session_state.last_context_ids = []
            st.session_state.last_question = ""
            st.rerun()

        st.divider()
        st.subheader("📊 Βάση Γνώσης")
        c1, c2 = st.columns(2)
        c1.metric("Κόμβοι", stats["nodes"])
        c2.metric("Ακμές", stats["edges"])
        c3, c4 = st.columns(2)
        c3.metric("Chunks", stats["chunks"])
        c4.metric("Κοινότητες", stats["communities"])

        with st.expander(f"📄 Έγγραφα PDF ({stats['pdfs']})"):
            for pdf_name in eng.list_documents():
                st.markdown(f"- {pdf_name}")

    # =========================================================================
    # ΚΥΡΙΩΣ ΠΕΡΙΟΧΗ (3 TABS)
    # =========================================================================
    tab_chat, tab_graph, tab_comms = st.tabs(
        ["💬 Συνομιλία GraphRAG", "🕸️ Διαδραστικός Γράφος", "🧩 Κοινότητες (Louvain)"]
    )

    # -------------------------------------------------------------------------
    # TAB 1: CHAT & 3-WAY COMPARISON
    # -------------------------------------------------------------------------
    with tab_chat:
        st.subheader("Διάλογος με τη Βιβλιοθήκη Εγγράφων")

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                if msg.get("is_compare"):
                    cols = st.columns(3)
                    for col, (title, sub_res) in zip(cols, msg["compare_results"]):
                        with col:
                            st.markdown(f"### {title}")
                            st.caption(f"Μοντέλο: `{sub_res['model_used']}`")
                            st.markdown(sub_res["answer"])
                            render_evidence(sub_res)
                else:
                    if msg.get("meta_badge"):
                        st.caption(msg["meta_badge"])
                    st.markdown(msg["content"])
                    if msg.get("result"):
                        render_evidence(msg["result"])

        if user_query := st.chat_input("Κάνε μια ερώτηση στα PDF σου..."):
            st.session_state.messages.append({"role": "user", "content": user_query})
            with st.chat_message("user"):
                st.markdown(user_query)

            with st.chat_message("assistant"):
                if selected_mode == "compare":
                    with st.spinner("Τρέχουν και οι 3 μέθοδοι (Vector RAG, Graph Local, Graph Global)..."):
                        q_vec = eng.embed_query(genai_client, user_query)
                        res_vec = eng.ask_graphrag(
                            user_query, "vector", G, chroma_client, genai_client, communities,
                            history=[], hops=hops, top_k=top_k, query_vec=q_vec,
                        )
                        res_loc = eng.ask_graphrag(
                            user_query, "local", G, chroma_client, genai_client, communities,
                            history=[], hops=hops, top_k=top_k, query_vec=q_vec,
                        )
                        res_glob = eng.ask_graphrag(
                            user_query, "global", G, chroma_client, genai_client, communities,
                            history=[], hops=hops, top_k=top_k, query_vec=q_vec,
                        )

                    compare_pack = [
                        ("📄 Vector RAG", res_vec),
                        ("🔗 Graph Local", res_loc),
                        ("🌐 Graph Global", res_glob),
                    ]
                    cols = st.columns(3)
                    for col, (title, sub_res) in zip(cols, compare_pack):
                        with col:
                            st.markdown(f"### {title}")
                            st.caption(f"Μοντέλο: `{sub_res['model_used']}`")
                            st.markdown(sub_res["answer"])
                            render_evidence(sub_res)

                    st.session_state.last_highlighted_ids = res_loc["highlighted_ids"]
                    st.session_state.last_context_ids = res_loc["context_ids"]
                    st.session_state.last_question = user_query
                    st.session_state.messages.append(
                        {"role": "assistant", "is_compare": True, "compare_results": compare_pack}
                    )
                else:
                    with st.spinner(f"Ανάκτηση & απάντηση ({mode_label})..."):
                        res = eng.ask_graphrag(
                            user_query,
                            selected_mode,
                            G,
                            chroma_client,
                            genai_client,
                            communities,
                            history=st.session_state.history,
                            hops=hops,
                            top_k=top_k,
                        )

                    badge = f"Mode: **{res['effective_mode'].upper()}** | Μοντέλο: `{res['model_used']}`"
                    if res["router_reason"]:
                        badge += f" | Router: *{res['router_reason']}*"

                    st.caption(badge)
                    st.markdown(res["answer"])
                    render_evidence(res)

                    st.session_state.history.append((user_query, res["answer"]))
                    if res["highlighted_ids"]:
                        st.session_state.last_highlighted_ids = res["highlighted_ids"]
                        st.session_state.last_context_ids = res["context_ids"]
                        st.session_state.last_question = user_query

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": res["answer"],
                            "meta_badge": badge,
                            "result": res,
                        }
                    )

    # -------------------------------------------------------------------------
    # TAB 2: ΔΙΑΔΡΑΣΤΙΚΟΣ ΓΡΑΦΟΣ PYVIS ΜΕ HIGHLIGHTING
    # -------------------------------------------------------------------------
    with tab_graph:
        st.subheader("Οπτικοποίηση Γράφου Γνώσης (PyVis)")
        hl_ids = st.session_state.last_highlighted_ids
        ctx_ids = st.session_state.last_context_ids

        col_opt1, col_opt2 = st.columns([2, 3])
        with col_opt1:
            view_scope = st.radio(
                "Εύρος εμφάνισης",
                options=["Υπο-γράφος τελευταίας απάντησης", "Ολόκληρος γράφος"],
                horizontal=True,
                index=0 if hl_ids else 1,
            )
        with col_opt2:
            if hl_ids:
                st.info(
                    f"★ Φωτίζονται με **χρυσό** {len(hl_ids)} κόμβοι από την ερώτηση: "
                    f"«{st.session_state.last_question[:80]}»"
                )
            else:
                st.caption("Κάνε μια ερώτηση σε Graph Local / Global / Auto για να φωτιστούν οι σχετικοί κόμβοι.")

        show_full = (view_scope == "Ολόκληρος γράφος") or not hl_ids
        html_str = eng.render_pyvis_html(
            G,
            highlighted_ids=hl_ids,
            context_ids=ctx_ids,
            full_graph=show_full,
            height_px=650,
        )
        components.html(html_str, height=670, scrolling=False)

    # -------------------------------------------------------------------------
    # TAB 3: ΚΟΙΝΟΤΗΤΕΣ LOUVAIN
    # -------------------------------------------------------------------------
    with tab_comms:
        st.subheader(f"Θεματικές Κοινότητες Louvain ({len(communities)})")
        search_term = st.text_input("Φιλτράρισμα κοινοτήτων (τίτλος ή οντότητα):", "")
        filtered_comms = [
            c
            for c in communities
            if not search_term.strip()
            or search_term.lower() in c["title"].lower()
            or search_term.lower() in c["summary"].lower()
            or any(search_term.lower() in n.lower() for n in c.get("top_entity_names", []))
        ]

        for comm in filtered_comms:
            header = (
                f"[{comm['community_id']}] {comm['title']} — "
                f"{comm['size']} κόμβοι | Rating: {comm['rating']}/10"
            )
            with st.expander(header):
                st.markdown(f"**Πηγές:** {', '.join(comm.get('sources', []))}")
                st.markdown(comm["summary"])
                if comm.get("key_findings"):
                    st.markdown("**Κύρια ευρήματα:**")
                    for f in comm["key_findings"]:
                        st.markdown(f"- {f}")
                if comm.get("top_entity_names"):
                    st.caption("Κύριες οντότητες: " + ", ".join(comm["top_entity_names"]))


if __name__ == "__main__":
    main()
