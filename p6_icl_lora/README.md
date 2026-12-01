# Task 6: In-Context Learning vs LoRA Fine-tuning

Streamlit app that compares the base SmolLM2-135M with 0, 1, 3 or 5 examples in the prompt against the same model with a LoRA adapter. The user types any instruction, and the app shows the full prompt and the output.

- Base model: HuggingFaceTB/SmolLM2-135M
- Dataset: yahma/alpaca-cleaned (first 2,000 examples)
- LoRA adapter on Hugging Face: https://huggingface.co/rashidiqra/smollm2-alpaca-lora
- Live app: https://YOUR-APP.streamlit.app

## Training settings

- LoRA rank 8, alpha 16, target modules q_proj and v_proj
- 2 epochs, learning rate 2e-4, batch size 8, max length 256

| Item | Value |
|---|---|
| Trainable parameters | 460,800 |
| Total parameters | 134,975,808 |
| Percentage trainable | 0.341% |

## Results (score 0 to 2 per output, 5 test instructions)

| Setup | Total score (out of 10) |
|---|---|
| Base, 0 examples | 2 |
| Base, 3 examples | 3 |
| LoRA fine-tuned | 8 |

LoRA followed the instructions much better than the base model. Three examples in the prompt helped only a little, while the adapter, trained on 2,000 examples, gave the most consistent answers.

## Run locally

    pip install -r requirements.txt
    python -m streamlit run app.py
