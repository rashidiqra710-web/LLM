import streamlit as st
from sentence_transformers import SentenceTransformer, util

st.set_page_config(page_title="Semantic Similarity and Search")

@st.cache_resource
def load_model():
    return SentenceTransformer("rashidiqra/minilm-stsb")

model = load_model()

st.title("Semantic Similarity and Search")
st.caption("Model loaded from the Hugging Face Hub: rashidiqra/minilm-stsb")

tab1, tab2 = st.tabs(["Similarity", "Search"])

with tab1:
    s1 = st.text_input("Sentence 1", "A man is playing a guitar.")
    s2 = st.text_input("Sentence 2", "Someone is playing an instrument.")
    if s1.strip() and s2.strip():
        emb = model.encode([s1, s2], convert_to_tensor=True)
        score = util.cos_sim(emb[0], emb[1]).item()
        st.metric("Cosine similarity", f"{score:.3f}")

with tab2:
    text = st.text_area(
        "Paste about ten sentences (one per line)",
        "How do I reset my password?\n"
        "Where can I download my invoice?\n"
        "How do I change my email address?\n"
        "The app crashes when I open settings.\n"
        "How can I cancel my subscription?\n"
        "I forgot my login details.\n"
        "How do I contact support?\n"
        "Can I update my billing information?\n"
        "The website is very slow today.\n"
        "How do I delete my account?",
        height=250,
    )
    query = st.text_input("Query", "I cannot log in")
    if st.button("Search"):
        sentences = [l.strip() for l in text.splitlines() if l.strip()]
        if not sentences or not query.strip():
            st.warning("Enter some sentences and a query.")
        else:
            corpus_emb = model.encode(sentences, convert_to_tensor=True)
            query_emb = model.encode(query, convert_to_tensor=True)
            hits = util.semantic_search(query_emb, corpus_emb, top_k=min(3, len(sentences)))[0]
            for rank, h in enumerate(hits, 1):
                st.write(f"**{rank}.** {sentences[h['corpus_id']]}  \nScore: {h['score']:.3f}")
