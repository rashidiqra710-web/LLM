import streamlit as st
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "HuggingFaceTB/SmolLM2-135M"
ADAPTER = "rashidiqra/smollm2-alpaca-lora"

st.set_page_config(page_title="In-Context Learning vs LoRA", layout="wide")

HEADER = "Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n"

EXAMPLES = [
    ("Name three primary colors.", "The three primary colors are red, blue, and yellow."),
    ("What is the capital of France?", "The capital of France is Paris."),
    ("Give one tip for staying healthy.", "Drink enough water every day."),
    ("Translate 'good morning' into Spanish.", "Buenos dias."),
    ("Write a short sentence about the moon.", "The moon glows softly in the night sky."),
]


def block(instruction, response=None):
    s = f"### Instruction:\n{instruction}\n\n### Response:\n"
    if response is not None:
        s += response
    return s


def build_prompt(instruction, shots):
    p = HEADER
    for ins, res in EXAMPLES[:shots]:
        p += block(ins, res) + "\n\n"
    return p + block(instruction)


@st.cache_resource
def load():
    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(BASE)
    model = PeftModel.from_pretrained(base, ADAPTER)
    model.eval()
    return tok, model


tok, model = load()

st.title("In-Context Learning vs LoRA Fine-tuning")
st.caption(f"Base model: {BASE} | Adapter from the Hub: {ADAPTER}")

mode = st.radio(
    "Mode",
    ["Base model, 0 examples", "Base model, 1 example", "Base model, 3 examples",
     "Base model, 5 examples", "Fine-tuned model (LoRA)"],
)
instruction = st.text_area("Your instruction", "Give two tips for learning to code.", height=100)
max_new = st.slider("Max new tokens", 20, 200, 100)

with st.expander("Few-shot examples that can be placed in the prompt"):
    for ins, res in EXAMPLES:
        st.write(f"**{ins}**  \n{res}")

if st.button("Generate"):
    if not instruction.strip():
        st.warning("Please type an instruction.")
        st.stop()

    use_lora = mode.startswith("Fine-tuned")
    shots = 0 if use_lora else int(mode.split(", ")[1].split()[0])
    prompt = build_prompt(instruction.strip(), shots)

    inputs = tok(prompt, return_tensors="pt")
    with st.spinner("Generating..."):
        with torch.no_grad():
            if use_lora:
                out = model.generate(**inputs, do_sample=False, max_new_tokens=max_new,
                                     repetition_penalty=1.1, pad_token_id=tok.eos_token_id)
            else:
                with model.disable_adapter():
                    out = model.generate(**inputs, do_sample=False, max_new_tokens=max_new,
                                         repetition_penalty=1.1, pad_token_id=tok.eos_token_id)
    new_text = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    answer = new_text.split("###")[0].strip()

    st.subheader("Full prompt sent to the model")
    st.code(prompt, language="text")
    st.subheader("Model output")
    st.write(answer if answer else "(empty output)")
