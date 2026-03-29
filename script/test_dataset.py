from unsloth import FastLanguageModel
from datasets import load_dataset as hf_load_dataset
from src.dataset import TripletExtractionDataset

raw_dataset = hf_load_dataset("Babelscape/rebel-dataset", split="train")

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen2.5-0.5B-Instruct-bnb-4bit",
    max_seq_length=1024,
    load_in_4bit=True,
    dtype=None,
)

dataset = TripletExtractionDataset(
    raw_dataset=raw_dataset,
    tokenizer=tokenizer,
    max_seq_length=1024,
    num_samples=5000,
)

print(dataset[0])