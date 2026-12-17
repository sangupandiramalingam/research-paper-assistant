"""Run with: streamlit run app.py"""
from pathlib import Path
import streamlit as st
import rag

st.set_page_config(page_title="Research Paper Assistant", page_icon="📚")


@st.cache_resource
def embeddings():
    return rag.make_embeddings()


@st.cache_resource
def llm():
    return rag.make_llm()


def display(result):
    answer, chunks, cited = result
    st.write(answer)
    st.caption("Cited sources: " + (", ".join(dict.fromkeys(map(rag.label, cited)))
                                   or "None"))
    with st.expander("Retrieved snippets"):
        for chunk in chunks:
            st.markdown(f"**{rag.label(chunk)}**")
            st.text(chunk.page_content)


def run(action):
    try:
        with st.spinner("Generating with local Llama 3.2…"):
            display(action())
    except Exception as exc:
        st.error(str(exc))


st.title("Research Paper Assistant")
st.caption("Local RAG • Answers are based on excerpts; verify claims against the PDFs.")
with st.sidebar:
    uploads = st.file_uploader("Upload research PDFs", type="pdf", accept_multiple_files=True)
    if st.button("Process papers", type="primary"):
        try:
            with st.spinner("Loading PDFs and embedding new text…"):
                rag.PAPERS.mkdir(exist_ok=True)
                for upload in uploads or []:
                    # Basenames prevent uploads from writing outside papers/.
                    name = Path(upload.name.replace("\\", "/")).name
                    if Path(name).suffix.lower() != ".pdf" or ":" in name or Path(name).is_reserved():
                        raise ValueError("Choose a valid PDF filename.")
                    with (rag.PAPERS / name).open("xb") as target:
                        target.write(upload.getvalue())
                store, warnings = rag.process_papers(embeddings(), st.session_state.get("store"))
                st.session_state.store = store
                for warning in warnings:
                    st.warning(warning)
                st.success("Processing finished.")
        except Exception as exc:
            st.error(f"Indexing failed: {exc}")

store = st.session_state.get("store")
names = rag.paper_names(store)
selected = st.sidebar.multiselect("Papers to search (all selected by default)", names, default=names)
k = st.sidebar.slider("Top-k snippets (per paper for comparisons)", 1, 8, 4)
if not names:
    st.info("Click Process papers to index PDFs in papers/ or your uploads.")
    st.stop()

ask_tab, compare_tab, summary_tab = st.tabs(["Ask", "Compare", "Summarize"])
with ask_tab:
    question = st.text_input("Ask a question about the selected papers")
    if st.button("Answer", disabled=not question.strip() or not selected):
        run(lambda: rag.answer_question(store, llm(), question, selected, k))
with compare_tab:
    pair = st.multiselect("Pick exactly two papers", names, max_selections=2)
    topic = st.text_input("Comparison topic", "methodology")
    if st.button("Compare papers", disabled=len(pair) != 2 or not topic.strip()):
        run(lambda: rag.compare(store, llm(), pair[0], pair[1], topic, k))
with summary_tab:
    paper = st.selectbox("Paper to summarize", names)
    st.caption("Uses the most relevant excerpts; it may miss details elsewhere in the paper.")
    if st.button("Summarize paper"):
        run(lambda: rag.summarize(store, llm(), paper, k))
