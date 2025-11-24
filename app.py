import streamlit as st
import sys, os

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.rag_chain import RAGChain

st.set_page_config(
    page_title="RAG AI Chatbot",
    page_icon=" ",
    layout="centered"
)

st.title("RAG AI Chatbot")
st.write(
    "Ask any cardiology question. The system first checks the Clinical Cardiology PDF. "
    "If the answer is missing or incomplete, it automatically uses Web Search."
)


response_mode = st.radio(
    "Select response style:",
    ("Concise", "Detailed"),
    horizontal=True
)

mode_map = {
    "Concise": "concise",
    "Detailed": "detailed"
}
selected_mode = mode_map[response_mode]

query = st.text_input("Enter your medical question:")


if st.button("Search"):
    if not query.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Processing your query..."):
            chain = RAGChain(mode=selected_mode)
            result = chain.answer(query)

       
        st.subheader("Answer")

        st.markdown(result["answer"])
        st.subheader("Sources")

        if result["sources"] == "WEB_SEARCH":
            st.info("Answer generated using Web Search")
        else:
            st.write("**Retrieved from PDF:**")
            for src in result["sources"]:
                st.write(f"- **Page {src['page']}** — Similarity: `{src['sim']:.3f}`")
