import streamlit as st
from sentence_transformers import SentenceTransformer, util

MODEL_ID = "rashidiqra/minilm-stsb"

@st.cache_resource
def load_model():
    return SentenceTransformer(MODEL_ID)

model = load_model()

st.title("Semantic Similarity and Search (fine-tuned MiniLM)")
tab1, tab2 = st.tabs(["Similarity", "Search"])

# ---------- Tab 1: Similarity ----------
with tab1:
    s1 = st.text_input("Sentence 1", "A man is playing a guitar.")
    s2 = st.text_input("Sentence 2", "Someone is playing an instrument.")
    if st.button("Compute similarity"):
        emb = model.encode([s1, s2], convert_to_tensor=True)
        score = util.cos_sim(emb[0], emb[1]).item()
        st.metric("Cosine similarity", f"{score:.3f}")

# ---------- Tab 2: Search ----------
DEFAULT_DOCS = """How to reset your password
Change your email address in account settings
Our support team is open from Monday to Friday
How to download your invoice
Pricing plans for small teams
How to delete your account permanently
Contact support by live chat
Update your payment method
How to enable two-factor login
Report a bug or a problem with the app"""

with tab2:
    docs_text = st.text_area("Paste about ten sentences (one per line)", DEFAULT_DOCS, height=260)
    query = st.text_input("Query", "I forgot my password")
    if st.button("Search"):
        docs = [d.strip() for d in docs_text.splitlines() if d.strip()]
        if not docs or not query.strip():
            st.warning("Please enter some sentences and a query.")
        else:
            doc_emb = model.encode(docs, convert_to_tensor=True)
            q_emb = model.encode(query, convert_to_tensor=True)
            scores = util.cos_sim(q_emb, doc_emb)[0]
            top = scores.topk(min(3, len(docs)))
            st.subheader("Top 3 closest sentences")
            for rank, (s, i) in enumerate(zip(top.values.tolist(), top.indices.tolist()), start=1):
                st.write(f"**{rank}. {docs[i]}**  (score: {s:.3f})")
