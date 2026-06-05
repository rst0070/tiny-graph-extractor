import random

from transformers import AutoTokenizer
from datasets import load_dataset as hf_load_dataset

from src.dataset import SFTRebelDataset

raw_dataset = hf_load_dataset("Babelscape/rebel-dataset", split="train")

tokenizer = AutoTokenizer.from_pretrained("unsloth/Qwen3.5-0.8B")
dataset = SFTRebelDataset(
    raw_dataset=raw_dataset,
    tokenizer=tokenizer,
    content_as_list=False,
    num_samples=5000,
)

indices = random.sample(range(len(dataset)), 10)

blocks = []
for idx in indices:
    item = dataset[idx]
    text = tokenizer.decode(item["input_ids"])
    blocks.append(f"## item {idx}\n\n{text}")

with open("docs/eval/sft_sample_items.md", "w") as f:
    f.write("\n\n".join(blocks))
