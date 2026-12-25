"""Streamlit interface for document evidence search."""

import json
import logging
import sys
import threading
import time
from pathlib import Path
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from retrieval import Retriever


# Support both the project folders and flat Colab uploads.
INDEX_PATH = ROOT / "data" / "index" / "semantic_index.npz"
CHUNKS_PATH = ROOT / "data" / "processed" / "chunks.jsonl"

if not INDEX_PATH.is_file():
    INDEX_PATH = ROOT / "semantic_index.npz"

if not CHUNKS_PATH.is_file():
    CHUNKS_PATH = ROOT / "chunks.jsonl"


@st.cache_resource
def shared_model_state(model_id, model_revision):
    return {"model": None, "lock": threading.Lock()}


def search_documents(query, method, top_k):
    started = time.perf_counter()

    # Each request owns its SQLite connection
    with Retriever(INDEX_PATH, CHUNKS_PATH) as retriever:
        state = shared_model_state(retriever.metadata["model_id"],
                                   retriever.metadata["model_revision"])

        with state["lock"]:
            retriever.model = state["model"]

            try:
                results = retriever.search(query, method=method, top_k=top_k)
            finally:
                state["model"] = retriever.model

    return results, time.perf_counter() - started


def main():
    st.set_page_config(page_title="Document Intelligence",
                       page_icon="🔎",
                       layout="wide")

    st.title("Document Intelligence")
    st.write("Find relevant passages across NIST AI risk publications using keyword, semantic, and hybrid search."
             "Explore ranked excerpts with direct links to source pages.")

    if not INDEX_PATH.is_file() or not CHUNKS_PATH.is_file():
        st.error("Required search data is missing from the deployment.")
        st.stop()

    with st.form("search_form"):
        query = st.text_input("Question or search phrase",
                              placeholder="What is confabulation?",
                              max_chars=2000)

        left, right = st.columns(2)

        with left:
            method = st.selectbox("Search method",
                                  ["semantic", "keyword", "hybrid"])

        with right:
            top_k = st.slider("Number of excerpts",
                              min_value=1,
                              max_value=10,
                              value=3)

        submitted = st.form_submit_button("Search")

    if submitted:
        st.session_state.pop("search_result", None)
        query = query.strip()

        if not query:
            st.warning("Enter a question or search phrase.")
        else:
            try:
                with st.spinner("Searching documents…"):
                    results, elapsed = search_documents(query, method, top_k)

                st.session_state["search_result"] = {"query": query,
                                                     "method": method,
                                                     "elapsed_seconds": round(elapsed, 3),
                                                     "results": results}

            except ValueError as error:
                st.error(str(error))
            except Exception:
                logging.exception("Document search failed")
                st.error("Search is unavailable. Check the deployment logs.")

    saved = st.session_state.get("search_result")

    if saved is None:
        st.caption("Try: What is confabulation? · "
                   "What are the four functions of the AI RMF Core?")
        return

    results = saved["results"]

    if not results:
        st.info("No matching excerpts found. Try another search phrase.")
        return

    st.caption(f"{len(results)} excerpts · "
               f"{saved['elapsed_seconds']:.2f} seconds")

    for rank, chunk in enumerate(results, start=1):
        with st.container(border=True):
            st.subheader(f"{rank}. {chunk['filename']} — "
                         f"PDF page {chunk['pdf_page']}")

            # Reflow PDF line breaks for easier reading.
            st.write(" ".join(chunk["text"].split()))

            source_url = (f"{chunk['source_url']}#page={chunk['pdf_page']}")
            st.link_button("Open source page", source_url)

            with st.expander("Retrieval details"):
                st.write("Chunk:", chunk["chunk_id"])

                if saved["method"] == "semantic":
                    st.write("Cosine similarity:",
                             round(chunk["semantic_score"], 4))
                elif saved["method"] == "keyword":
                    st.write("Keyword score:",
                             round(chunk["keyword_score"], 4))
                else:
                    st.write("RRF score:",
                             round(chunk["rrf_score"], 6))
                    st.write("Keyword rank:", chunk["keyword_rank"])
                    st.write("Semantic rank:", chunk["semantic_rank"])

                st.caption("Scores indicate ranking, not answer confidence.")

    st.download_button("Download search results",
                       data=json.dumps(saved, indent=2, ensure_ascii=False),
                       file_name="search_results.json",
                       mime="application/json")


if __name__ == "__main__":
    main()
