# Task 4: Fine-tuned GPT-2 Story Generator

GPT-2 fine-tuned on the first 2,000 stories of TinyStories. The Streamlit app has a prompt box, sliders for temperature, top-k, top-p and max new tokens, a Generate button, and a button that shows three versions at temperatures 0.3, 0.8 and 1.3.

- Base model: gpt2
- Dataset: roneneldan/TinyStories (first 2,000 stories)
- Fine-tuned model on Hugging Face: https://huggingface.co/rashidiqra/gpt2-stories
- Live app: https://YOUR-APP.streamlit.app

## Results

| Model | Perplexity (100 held-out stories) |
|---|---|
| Base gpt2 | 13.48 |
| Fine-tuned | 6.32 |

Training loss per epoch:

| Epoch | Training loss |
|---|---|
| 1 | 2.3195 |
| 2 | 2.1035 |
| 3 | 2.0329 |

## Run locally

pip install -r requirements.txt
python -m streamlit run app.py
