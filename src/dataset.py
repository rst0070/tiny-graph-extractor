import random
from typing import TypedDict

from torch.utils.data import Dataset
from datasets import Dataset as HfDataset
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from src.type import Graph
from src.prompt import PromptVariant, build_messages


class SFTRebelItem(TypedDict):
    input_ids: list[int]
    prompt_length: int


class GRPORebelItem(TypedDict):
    prompt_ids: list[int]
    gold_output: Graph
    source_text: str


class _RebelDatasetBase(Dataset):
    """Shared init + selection. Subclasses define __getitem__."""

    # REBEL's subject often lives only in the page title while `context` refers
    # to it by pronoun, so the title must be injected into the source text.
    # Rotating the injection format stops the model from keying off one fixed
    # scaffold and keeps it robust to title-less inputs at inference.
    _LABELED_FORMATS = [
        lambda t, c: f"Title: {t}\n\n{c}",
        lambda t, c: f"# {t}\n\n{c}",
        lambda t, c: f'From the Wikipedia article "{t}":\n\n{c}',
        lambda t, c: f"[title: {t}]\n{c}",
    ]
    _INLINE_FORMATS = [
        lambda t, c: f"{t}. {c}",
        lambda t, c: f"{t} — {c}",
        lambda t, c: f"About {t}: {c}",
        lambda t, c: f"This article is about {t}. {c}",
    ]
    _PLAIN_FORMATS = [lambda t, c: c]

    def __init__(
        self,
        raw_dataset: HfDataset,
        tokenizer: PreTrainedTokenizerBase,
        content_as_list: bool,
        num_samples: int = 5000,
        prompt_variant: PromptVariant = "minimal",
    ):
        self.tokenizer = tokenizer
        self.content_as_list = content_as_list
        self.prompt_variant = prompt_variant
        self.raw_dataset: HfDataset = raw_dataset.shuffle(seed=42).select(
            range(min(num_samples, len(raw_dataset)))
        )
        self.cache: dict = {}
        self.epoch = 0

    def __len__(self):
        return len(self.raw_dataset)

    def set_epoch(self, epoch: int) -> None:
        """Select the epoch whose source-format seeds this dataset renders with."""
        if epoch != self.epoch:
            self.epoch = epoch
            self.cache.clear()

    @staticmethod
    def _context_self_contained(context: str, gold: Graph) -> bool:
        """Whether every gold relation endpoint already appears in `context`."""
        endpoints = {t.head for t in gold.relations} | {t.tail for t in gold.relations}
        return all(e in context for e in endpoints)

    def _render_source(self, raw_item: dict, gold: Graph, idx: int) -> str:
        """Combine title and context into one source string, format chosen by
        an RNG seeded from (idx, epoch) so rotation is reproducible per epoch."""
        rng = random.Random(f"{idx}:{self.epoch}")
        title = raw_item.get("title", "").strip()
        context = raw_item["context"].strip()
        if not title:
            return context

        if self._context_self_contained(context, gold):
            groups = [
                (self._INLINE_FORMATS, 0.35),
                (self._LABELED_FORMATS, 0.25),
                (self._PLAIN_FORMATS, 0.4),
            ]
        else:
            groups = [(self._INLINE_FORMATS, 0.6), (self._LABELED_FORMATS, 0.4)]

        formats = [g for g, _ in groups]
        weights = [w for _, w in groups]
        chosen = rng.choices(formats, weights=weights, k=1)[0]
        return rng.choice(chosen)(title, context)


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
        source_text = self._render_source(raw_item, graph, idx)

        prompt_messages = build_messages(
            source_text,
            content_as_list=self.content_as_list,
            prompt_variant=self.prompt_variant,
        )
        full_messages = build_messages(
            source_text,
            content_as_list=self.content_as_list,
            prompt_variant=self.prompt_variant,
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
        source_text = self._render_source(raw_item, gold, idx)

        prompt_messages = build_messages(
            source_text,
            content_as_list=self.content_as_list,
            prompt_variant=self.prompt_variant,
        )
        prompt_text = self.tokenizer.apply_chat_template(
            prompt_messages, tokenize=False, add_generation_prompt=True
        )
        prompt_ids = self.tokenizer.encode(prompt_text, add_special_tokens=False)

        item: GRPORebelItem = {
            "prompt_ids": prompt_ids,
            "gold_output": gold,
            "source_text": source_text,
        }
        self.cache[idx] = item
        return item
