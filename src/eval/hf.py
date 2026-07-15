"""Shared batched-generation logic for HuggingFace/Unsloth extractors."""

import torch

from src.eval.base import Extractor, ExtractionResult
from src.prompt import PromptVariant, build_messages
from src.type import Graph
from src.util import extract_json


class HFExtractor(Extractor):
    """Extractor backed by an HF/Unsloth causal LM, generating a whole batch
    of prompts in one `model.generate` call.

    Subclasses load the model and set `model`, `tokenizer`, `content_as_list`,
    and `prompt_variant`."""

    model: object
    tokenizer: object
    content_as_list: bool
    prompt_variant: PromptVariant
    max_new_tokens: int = 1024

    def extract_batch(self, texts: list[str]) -> list[ExtractionResult]:
        prompts = [
            self.tokenizer.apply_chat_template(
                build_messages(
                    text,
                    content_as_list=self.content_as_list,
                    prompt_variant=self.prompt_variant,
                ),
                tokenize=False,
                add_generation_prompt=True,
            )
            for text in texts
        ]

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Left-padding is mandatory for decoder-only batched generation: with
        # right-padding the generated tokens land at the wrong positions.
        prev_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"
        try:
            enc = self.tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            )
        finally:
            self.tokenizer.padding_side = prev_side

        input_ids = enc["input_ids"].to(self.model.device)
        attention_mask = enc["attention_mask"].to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        prompt_len = input_ids.shape[1]
        raws = self.tokenizer.batch_decode(
            outputs[:, prompt_len:], skip_special_tokens=True
        )
        return [
            ExtractionResult(graph=Graph.from_json(extract_json(raw)), raw_output=raw)
            for raw in raws
        ]
