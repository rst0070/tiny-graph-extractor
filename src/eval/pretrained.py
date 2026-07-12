"""Base Qwen extractor — no fine-tuning."""

from src.eval.hf import HFExtractor
from src.prompt import PromptVariant


class PretrainedExtractor(HFExtractor):
    def __init__(
        self,
        content_as_list: bool,
        prompt_variant: PromptVariant = "schema_examples",
        model_name: str = "unsloth/Qwen2.5-0.5B-Instruct-bnb-4bit",
        max_seq_length: int = 4096,
    ):
        from unsloth import FastLanguageModel

        from src.util import load_unsloth_model

        self.model, self.tokenizer = load_unsloth_model(
            model_name=model_name,
            max_seq_length=max_seq_length,
            load_in_4bit=True,
        )
        FastLanguageModel.for_inference(self.model)
        self.content_as_list = content_as_list
        self.prompt_variant = prompt_variant
