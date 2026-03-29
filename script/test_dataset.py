from transformers import AutoTokenizer
from datasets import load_dataset as hf_load_dataset
from src.dataset import TripletExtractionDataset

raw_dataset = hf_load_dataset("Babelscape/rebel-dataset", split="train")

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
dataset = TripletExtractionDataset(
    raw_dataset=raw_dataset,
    tokenizer=tokenizer,
    max_seq_length=1024,
    num_samples=5000,
)

print(dataset[3333])