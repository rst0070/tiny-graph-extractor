"""Merge the LoRA adapter into the base model and push it to the Hugging Face Hub."""

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "unsloth/Qwen3.5-0.8B"
CHECKPOINT = "outputs/qwen3.5-0.8b-sft/step_20000"
MERGED_DIR = "outputs/qwen3.5-0.8b-sft/step_20000-merged"
REPO_ID = "rst0070/tiny-graph-extractor-qwen3.5-0.8b"
DTYPE = torch.bfloat16


def main() -> None:
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, dtype=DTYPE, low_cpu_mem_usage=True
    )
    merged = PeftModel.from_pretrained(base, CHECKPOINT).merge_and_unload()
    merged.save_pretrained(MERGED_DIR, safe_serialization=True)

    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT)
    tokenizer.save_pretrained(MERGED_DIR)

    merged.push_to_hub(REPO_ID)
    tokenizer.push_to_hub(REPO_ID)


if __name__ == "__main__":
    main()
