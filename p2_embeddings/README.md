# Task 2: Semantic Similarity and Search

Fine-tuned sentence embedding model with a Streamlit app (Similarity tab and Search tab).

- Base model: sentence-transformers/all-MiniLM-L6-v2
- Dataset: sentence-transformers/stsb (train for training, validation for evaluation)
- Fine-tuned model on Hugging Face: https://huggingface.co/rashidiqra/minilm-stsb
- Live app: https://YOUR-APP.streamlit.app

## Results (Spearman correlation on STSB validation)

| Model | Spearman |
|---|---|
| Before fine-tuning | YOUR_BEFORE_SCORE |
| After fine-tuning (2 epochs, batch size 16) | YOUR_AFTER_SCORE |

## Run locally

pip install -r requirements.txt
python -m streamlit run app.py
