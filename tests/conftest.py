import pytest
from datasets import Dataset as HfDataset
from transformers import AutoTokenizer


@pytest.fixture(scope="session")
def tokenizer():
    """Real Qwen2.5-0.5B-Instruct tokenizer. Session-scoped: loads once per test run."""
    return AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")


@pytest.fixture
def tiny_rebel_dataset() -> HfDataset:
    """Two REBEL items, in-memory. Real HfDataset so .shuffle/.select work."""
    return HfDataset.from_list(
        [
            {
                "context": "Apple was founded by Steve Jobs.",
                "triplets": "<triplet> Apple <subj> Steve Jobs <obj> founded by",
            },
            {
                "context": "Microsoft was founded by Bill Gates.",
                "triplets": "<triplet> Microsoft <subj> Bill Gates <obj> founded by",
            },
        ]
    )
