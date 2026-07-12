from typing import TypedDict

from torch.utils.data import Dataset
from datasets import Dataset as HfDataset
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from src.type import Graph
from src.prompt import build_messages


class SFTRebelItem(TypedDict):
    input_ids: list[int]
    prompt_length: int


class GRPORebelItem(TypedDict):
    prompt_ids: list[int]
    gold_output: Graph
    source_text: str


class _RebelDatasetBase(Dataset):
    """Shared init + selection. Subclasses define __getitem__."""

    def __init__(
        self,
        raw_dataset: HfDataset,
        tokenizer: PreTrainedTokenizerBase,
        content_as_list: bool,
        num_samples: int = 5000,
    ):
        self.tokenizer = tokenizer
        self.content_as_list = content_as_list
        self.raw_dataset: HfDataset = raw_dataset.shuffle(seed=42).select(
            range(min(num_samples, len(raw_dataset)))
        )
        self.cache: dict = {}

    def __len__(self):
        return len(self.raw_dataset)


class SFTRebelDataset(_RebelDatasetBase):
    """Returns full prompt+response sequences for SFT, with the prompt boundary marked."""

    def precompute_lengths(self) -> tuple[list[int], list[int]]:
        total_lengths: list[int] = []
        label_lengths: list[int] = []
        for i in range(len(self)):
            item = self[i]
            total_lengths.append(len(item["input_ids"]))
            label_lengths.append(len(item["input_ids"]) - item["prompt_length"])
        return total_lengths, label_lengths

    def __getitem__(self, idx) -> SFTRebelItem:
        if idx in self.cache:
            return self.cache[idx]

        raw_item = self.raw_dataset[idx]
        graph = Graph.from_rebel(raw_item["triplets"])

        prompt_messages = build_messages(
            raw_item["context"], content_as_list=self.content_as_list
        )
        full_messages = build_messages(
            raw_item["context"],
            content_as_list=self.content_as_list,
            assistant_response=graph.to_response(),
        )

        prompt_text = self.tokenizer.apply_chat_template(
            prompt_messages, tokenize=False, add_generation_prompt=True
        )
        prompt_ids = self.tokenizer.encode(prompt_text, add_special_tokens=False)

        full_text = self.tokenizer.apply_chat_template(
            full_messages, tokenize=False, add_generation_prompt=False
        )
        full_ids = self.tokenizer.encode(full_text, add_special_tokens=False)

        item: SFTRebelItem = {
            "input_ids": full_ids,
            "prompt_length": len(prompt_ids),
        }
        self.cache[idx] = item
        return item


class GRPORebelDataset(_RebelDatasetBase):
    """Returns prompt-only token ids plus the gold Graph for reward computation."""

    def __getitem__(self, idx) -> GRPORebelItem:
        if idx in self.cache:
            return self.cache[idx]

        raw_item = self.raw_dataset[idx]
        gold = Graph.from_rebel(raw_item["triplets"])

        prompt_messages = build_messages(
            raw_item["context"], content_as_list=self.content_as_list
        )
        prompt_text = self.tokenizer.apply_chat_template(
            prompt_messages, tokenize=False, add_generation_prompt=True
        )
        prompt_ids = self.tokenizer.encode(prompt_text, add_special_tokens=False)

        item: GRPORebelItem = {
            "prompt_ids": prompt_ids,
            "gold_output": gold,
            "source_text": raw_item["context"],
        }
        self.cache[idx] = item
        return item
