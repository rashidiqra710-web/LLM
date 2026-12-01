# Task 3: Emotion Classifier with Attention Inspection

DistilBERT fine-tuned on dair-ai/emotion (6 classes). The Streamlit app has a Classifier tab and an Attention tab.

- Base model: distilbert-base-uncased
- Dataset: dair-ai/emotion (4,000 train, 1,000 validation)
- Fine-tuned model on Hugging Face: https://huggingface.co/rashidiqra/distilbert-emotion
- Live app: https://YOUR-APP.streamlit.app

## Results

Validation accuracy: 0.858

## Run locally

pip install -r requirements.txt
python -m streamlit run app.py
