"""Base model + LoRA adapter extractor."""

from src.eval.hf import HFExtractor
from src.prompt import PromptVariant


class FinetunedExtractor(HFExtractor):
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
