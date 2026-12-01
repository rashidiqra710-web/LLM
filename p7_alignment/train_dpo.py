"""Train GPT-2 with DPO on the first 2,000 pairs of Anthropic/hh-rlhf and push it to the Hub.

Run in Colab after logging in to Hugging Face:
    !pip install -q -U transformers datasets accelerate trl
    !python train_dpo.py
"""
import torch
from datasets import load_dataset
from huggingface_hub import HfApi
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import DPOConfig, DPOTrainer

REPO = "rashidiqra/gpt2-dpo"
MARK = "\n\nAssistant:"


def split(ex):
    c, r = ex["chosen"], ex["rejected"]
    ci, ri = c.rfind(MARK), r.rfind(MARK)
    return {
        "prompt": c[: ci + len(MARK)],
        "chosen": c[ci + len(MARK):],
        "rejected": r[ri + len(MARK):],
        "prompt_r": r[: ri + len(MARK)],
    }


raw = load_dataset("Anthropic/hh-rlhf", split="train").select(range(2000))
train = raw.map(split, remove_columns=raw.column_names)
train = train.filter(
    lambda e: e["prompt"] == e["prompt_r"] and e["chosen"].strip() != "" and e["rejected"].strip() != ""
)
train = train.remove_columns(["prompt_r"])
print(len(train), "pairs kept")

tok = AutoTokenizer.from_pretrained("gpt2")
tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained("gpt2")

cfg = DPOConfig(
    output_dir="gpt2-dpo",
    beta=0.1,
    learning_rate=5e-6,
    num_train_epochs=1,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    max_length=256,
    logging_steps=10,
    save_strategy="no",
    fp16=torch.cuda.is_available(),
    report_to="none",
)

trainer = DPOTrainer(model=model, ref_model=None, args=cfg,
                     train_dataset=train, processing_class=tok)
result = trainer.train()
print("Training loss:", round(result.training_loss, 4))

trainer.model.push_to_hub(REPO)
tok.push_to_hub(REPO)
HfApi().upload_file(
    path_or_fileobj=(
        "# gpt2-dpo\n\nGPT-2 tuned with DPO (TRL, beta 0.1, lr 5e-6, 1 epoch) on the first 2,000 pairs "
        f"of Anthropic/hh-rlhf. Training loss: {result.training_loss:.4f}.\n\n"
        "Limitations: small model, small subset, one epoch, so behaviour changes only slightly. "
        "It can still produce harmful or biased text. Teaching demo only.\n"
    ).encode(),
    path_in_repo="README.md", repo_id=REPO, repo_type="model",
)
print("Done: https://huggingface.co/" + REPO)
