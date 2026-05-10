from abc import ABC, abstractmethod

from peft.peft_model import PeftModelForCausalLM
from transformers.tokenization_utils_base import PreTrainedTokenizerBase


class Trainer(ABC):
    """Pure interface. Subclasses define `train()` and own their setup."""

    @abstractmethod
    def train(self) -> tuple[PeftModelForCausalLM, PreTrainedTokenizerBase]: ...
