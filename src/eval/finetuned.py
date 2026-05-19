"""Base model + LoRA adapter extractor."""

import time

import torch

from src.eval.base import Extractor, ExtractionResult
from src.prompt import PromptVariant, build_messages
from src.type import Graph
from src.util import extract_json


class FinetunedExtractor(Extractor):
    def __init__(
        self,
        model_name: str,
        adapter_path: str,
        content_as_list: bool,
        prompt_variant: PromptVariant = "minimal",
        max_seq_length: int = 4096,
    ):
        from peft import PeftModel
        from unsloth import FastLanguageModel

        from src.util import load_unsloth_model

        base, self.tokenizer = load_unsloth_model(
            model_name=model_name,
            max_seq_length=max_seq_length,
            load_in_4bit=True,
        )
        self.model = PeftModel.from_pretrained(base, adapter_path)
        FastLanguageModel.for_inference(self.model)
        self.content_as_list = content_as_list
        self.prompt_variant = prompt_variant

    def extract(self, text: str) -> ExtractionResult:
        messages = build_messages(
            text,
            content_as_list=self.content_as_list,
            prompt_variant=self.prompt_variant,
        )
        inputs = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
        )
        if isinstance(inputs, torch.Tensor):
            input_ids = inputs.to(self.model.device)
        else:
            input_ids = inputs["input_ids"].to(self.model.device)

        start = time.perf_counter()
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=input_ids,
                max_new_tokens=512,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        latency = (time.perf_counter() - start) * 1000

        prompt_len = input_ids.shape[1]
        raw = self.tokenizer.decode(outputs[0][prompt_len:], skip_special_tokens=True)
        return ExtractionResult(
            graph=Graph.from_json(extract_json(raw)),
            latency_ms=latency,
            raw_output=raw,
        )
