import re

from transformers.modeling_utils import PreTrainedModel
from transformers.processing_utils import ProcessorMixin
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from src.type import F1Metrics, Graph

_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)\n```", re.DOTALL)


def extract_json(text: str) -> str:
    """Extract a JSON object string from possibly-noisy model output.

    Returns the input unchanged when nothing fence-like is found, so the
    caller can hand it straight to a JSON parser.
    """
    match = _FENCE_RE.search(text)
    if match:
        return match.group(1)
    return text


def ramp(x: float, lo: float, hi: float) -> float:
    """Clipped linear ramp: 0 at/below lo, 1 at/above hi, linear between."""
    return min(max((x - lo) / (hi - lo), 0.0), 1.0)


def _set_f1(predicted: set, gold: set) -> F1Metrics:
    """
    Precision / recall / F1 between two sets.

    - Both empty -> 1.0 (vacuously correct).
    - One empty, the other not -> 0.0 (no overlap possible).
    """
    if not predicted and not gold:
        return F1Metrics(precision=1.0, recall=1.0, f1=1.0)
    if not predicted or not gold:
        return F1Metrics(precision=0.0, recall=0.0, f1=0.0)

    true_positives = predicted & gold
    precision = len(true_positives) / len(predicted)
    recall = len(true_positives) / len(gold)
    f1 = (
        2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    )
    return F1Metrics(precision=precision, recall=recall, f1=f1)


def compute_f1(predicted: Graph, gold: Graph) -> tuple[F1Metrics, F1Metrics]:
    """
    Returns (entity F1, relation F1) between predicted and gold Graphs.
    """
    ent_f1 = _set_f1(set(predicted.entities), set(gold.entities))
    rel_f1 = _set_f1(set(predicted.relations), set(gold.relations))
    return ent_f1, rel_f1


def load_unsloth_model(
    model_name: str,
    max_seq_length: int,
    load_in_4bit: bool = True,
    dtype=None,
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """
    Load a model via Unsloth and normalize the returned tokenizer.

    Unsloth returns a `ProcessorMixin` for multimodal-capable checkpoints
    (e.g. Qwen3.5 / Qwen*-VL) and a plain `PreTrainedTokenizerBase` for
    text-only chat / instruct checkpoints. Every consumer in this repo only
    needs the inner tokenizer (encode, pad_token_id, apply_chat_template
    against the text chat template), so we unwrap `processor.tokenizer` here
    and let the rest of the codebase keep a single tokenizer contract.
    """
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        load_in_4bit=load_in_4bit,
        dtype=dtype,
    )

    if isinstance(tokenizer, ProcessorMixin):
        tokenizer = tokenizer.tokenizer

    assert isinstance(
        model, PreTrainedModel
    ), f"Model is {type(model)}, expected {PreTrainedModel}"
    assert isinstance(
        tokenizer, PreTrainedTokenizerBase
    ), f"Tokenizer is {type(tokenizer)}, expected {PreTrainedTokenizerBase}"
    assert (
        getattr(tokenizer, "chat_template", None) is not None
    ), f"Tokenizer for {model_name} has no chat_template"

    return model, tokenizer
