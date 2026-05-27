"""Merge the LoRA adapter into the base model and push it to the Hugging Face Hub.

Merging is done with the base still in 4-bit NF4 (the same precision used during
SFT in src/train/sft.py), then dequantized to bf16 as part of the merge. This
preserves training-time numerics: the merged weights equal what the forward
pass actually computed during training, instead of (bf16 base + LoRA fit on a
4-bit base), which would silently shift the model's output distribution.
"""

from unsloth import FastLanguageModel

CHECKPOINT = "outputs/qwen3.5-0.8b-sft/step_20000"
MERGED_DIR = "outputs/qwen3.5-0.8b-sft/step_20000-merged"
REPO_ID = "rst0070/tiny-graph-extractor-qwen3.5-0.8b"
MAX_SEQ_LENGTH = (
    4096  # keep in sync with max_seq_length in config/qwen3.5-0.8b-sft.yaml
)


def main() -> None:
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=CHECKPOINT,
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=True,
        dtype=None,
    )

    model.save_pretrained_merged(MERGED_DIR, tokenizer, save_method="merged_16bit")
    model.push_to_hub_merged(REPO_ID, tokenizer, save_method="merged_16bit")


if __name__ == "__main__":
    main()
