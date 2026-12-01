import math
import pandas as pd
import streamlit as st
import torch
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForSequenceClassification

REPO = "rashidiqra/distilbert-emotion"

st.set_page_config(page_title="Emotion Classifier", layout="wide")


@st.cache_resource
def load():
    tok = AutoTokenizer.from_pretrained(REPO)
    model = AutoModelForSequenceClassification.from_pretrained(
        REPO, output_attentions=True, attn_implementation="eager"
    )
    model.eval()
    return tok, model


tok, model = load()
labels = [model.config.id2label[i] for i in range(model.config.num_labels)]

st.title("Emotion Classifier with Attention Inspection")
st.caption(f"Model loaded from the Hugging Face Hub: {REPO}")

text = st.text_input("Enter a message", "I am so excited about my results!")

if not text.strip():
    st.warning("Please type a message.")
    st.stop()

inputs = tok(text, return_tensors="pt", truncation=True, max_length=128)
with torch.no_grad():
    out = model(**inputs)

probs = torch.softmax(out.logits, dim=-1)[0].numpy()
top = int(probs.argmax())

tab1, tab2 = st.tabs(["Classifier", "Attention"])

with tab1:
    c1, c2 = st.columns(2)
    c1.metric("Predicted emotion", labels[top])
    c2.metric("Confidence", f"{probs[top]:.1%}")
    st.bar_chart(pd.DataFrame({"probability": probs}, index=labels))

with tab2:
    n_layers = model.config.n_layers
    n_heads = model.config.n_heads
    layer = st.slider("Layer", 1, n_layers, 1)

    attn = out.attentions[layer - 1][0].numpy()  # (heads, seq, seq)
    tokens = tok.convert_ids_to_tokens(inputs["input_ids"][0])

    cols = 4
    rows = math.ceil(n_heads / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 4.5 * rows))
    axes = axes.flatten()
    for h in range(n_heads):
        ax = axes[h]
        ax.imshow(attn[h], cmap="viridis")
        ax.set_xticks(range(len(tokens)))
        ax.set_yticks(range(len(tokens)))
        ax.set_xticklabels(tokens, rotation=90, fontsize=7)
        ax.set_yticklabels(tokens, fontsize=7)
        ax.set_title(f"Layer {layer}, Head {h + 1}", fontsize=10)
    for k in range(n_heads, len(axes)):
        axes[k].axis("off")
    fig.tight_layout()
    st.pyplot(fig)
