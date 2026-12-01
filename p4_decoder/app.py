import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

REPO = "rashidiqra/gpt2-stories"

st.set_page_config(page_title="Story Generator", layout="wide")


@st.cache_resource
def load():
    tok = AutoTokenizer.from_pretrained(REPO)
    model = AutoModelForCausalLM.from_pretrained(REPO)
    model.eval()
    return tok, model


tok, model = load()


def generate(prompt, temperature, top_k, top_p, max_new):
    inputs = tok(prompt, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(
            **inputs,
            do_sample=True,
            temperature=float(temperature),
            top_k=int(top_k),
            top_p=float(top_p),
            max_new_tokens=int(max_new),
            pad_token_id=tok.eos_token_id,
        )
    return tok.decode(out[0], skip_special_tokens=True)


st.title("Story Opening Generator")
st.caption(f"Model loaded from the Hugging Face Hub: {REPO}")

prompt = st.text_area("Prompt", "Once upon a time, there was a little rabbit who", height=100)

c1, c2, c3, c4 = st.columns(4)
temperature = c1.slider("Temperature", 0.1, 1.5, 0.8, 0.05)
top_k = c2.slider("Top-k", 1, 100, 50)
top_p = c3.slider("Top-p", 0.1, 1.0, 0.95, 0.05)
max_new = c4.slider("Max new tokens", 10, 200, 80)

b1, b2 = st.columns(2)
go_one = b1.button("Generate")
go_three = b2.button("Generate 3 versions (0.3, 0.8, 1.3)")

if go_one or go_three:
    if not prompt.strip():
        st.warning("Please type a prompt.")
        st.stop()

if go_one and prompt.strip():
    with st.spinner("Writing..."):
        st.subheader("Story")
        st.write(generate(prompt, temperature, top_k, top_p, max_new))

if go_three and prompt.strip():
    cols = st.columns(3)
    for col, t in zip(cols, (0.3, 0.8, 1.3)):
        with col:
            st.subheader(f"Temperature {t}")
            with st.spinner("Writing..."):
                st.write(generate(prompt, t, top_k, top_p, max_new))
