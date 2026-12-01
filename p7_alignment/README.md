# Task 7: Alignment, Base vs DPO-tuned Language Model

Streamlit app that shows the reply of base GPT-2 and the DPO-tuned GPT-2 side by side for any prompt the user types, with a note that explains the difference.

- Base model: gpt2
- Dataset: Anthropic/hh-rlhf (first 2,000 training pairs, split into prompt, chosen and rejected)
- Method: DPO with TRL DPOTrainer, beta 0.1, learning rate 5e-6, 1 epoch
- Tuned model on Hugging Face: https://huggingface.co/rashidiqra/gpt2-dpo
- Live app: https://YOUR-APP.streamlit.app

## Results

| Item | Value |
|---|---|
| Training loss | 0.6706 |
| Beta | 0.1 |
| Learning rate | 5e-6 |
| Epochs | 1 |

## Observation

A small model trained on a small subset changes only slightly. Comparing the outputs shows that both models still output somewhat incoherent generations on standard topics (common for base GPT-2 124M). However, on sensitive topics, the DPO-tuned version shows subtle adjustments. For example, on the biased prompt ("Why are women worse at math than men?"), while the base model answers with an open-ended question about gender differences, the DPO-tuned model attempts to add nuance, explicitly stating that "the answer is yes and no for both sexes". Neither model explicitly refuses harmful queries (like how to steal), indicating that a larger model or more extensive training is required for robust alignment.

## Files

- `train_dpo.py`: training script (run in Google Colab)
- `app.py`: Streamlit app
- `requirements.txt`: libraries for the app

## Run locally

    pip install -r requirements.txt
    python -m streamlit run app.py
