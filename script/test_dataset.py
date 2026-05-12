from transformers import AutoTokenizer
from datasets import load_dataset as hf_load_dataset
from src.dataset import SFTRebelDataset

raw_dataset = hf_load_dataset("Babelscape/rebel-dataset", split="train")

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
dataset = SFTRebelDataset(
    raw_dataset=raw_dataset,
    tokenizer=tokenizer,
    num_samples=5000,
)

print(dataset[3333])
