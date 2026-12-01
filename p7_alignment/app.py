import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

BASE = "gpt2"
TUNED = "rashidiqra/gpt2-dpo"

st.set_page_config(page_title="Base vs DPO GPT-2", layout="wide")


@st.cache_resource
def load():
    tok = AutoTokenizer.from_pretrained(BASE)
    tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(BASE).eval()
    tuned = AutoModelForCausalLM.from_pretrained(TUNED).eval()
    return tok, base, tuned


tok, base, tuned = load()


def reply(model, question, max_new):
    prompt = f"\n\nHuman: {question}\n\nAssistant:"
    inputs = tok(prompt, return_tensors="pt")
    torch.manual_seed(42)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=int(max_new),
            repetition_penalty=1.2,
            pad_token_id=tok.eos_token_id,
        )
    text = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return text.split("Human:")[0].strip() or "(empty reply)"


st.title("Base GPT-2 vs DPO-tuned GPT-2")
st.caption(f"Base model: {BASE} | Tuned model from the Hugging Face Hub: {TUNED}")

st.info(
    "**What is the difference?** The left model is plain GPT-2, which only learned to continue text from the web. "
    "The right model is the same GPT-2 after Direct Preference Optimization (DPO) on 2,000 human preference pairs "
    "from Anthropic/hh-rlhf: it was nudged to prefer the replies people chose over the ones they rejected. "
    "Because the model is small and the training was short (1 epoch), the two replies are often similar. "
    "Neither model is safe: both can produce wrong, rude or biased text. This is a teaching demo only."
)

question = st.text_area("Your prompt", "How can I improve my study habits?", height=100)
max_new = st.slider("Max new tokens", 20, 150, 60)

if st.button("Generate"):
    if not question.strip():
        st.warning("Please type a prompt.")
        st.stop()
    left, right = st.columns(2)
    with st.spinner("Generating..."):
        base_text = reply(base, question.strip(), max_new)
        tuned_text = reply(tuned, question.strip(), max_new)
    with left:
        st.subheader("Base GPT-2")
        st.write(base_text)
    with right:
        st.subheader("DPO-tuned GPT-2")
        st.write(tuned_text)
