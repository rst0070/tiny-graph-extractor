"""
GRPO trainer — pure loss/reward math + concept-only trainer skeleton.

The training loop itself is reserved for a future PR; the math is tested.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from peft.peft_model import PeftModelForCausalLM
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from src.reward.reward import compute_reward
from src.train.base import Trainer
from src.train.config import GRPOConfig

__all__ = [
    "compute_reward",
    "compute_group_advantages",
    "get_per_token_logprobs",
    "compute_ratio",
    "clipped_surrogate",
    "per_token_kl",
    "grpo_loss",
    "GRPOTrainer",
]


def compute_group_advantages(rewards: list[float]) -> torch.Tensor:
    """
    Normalize a group of rewards to zero mean / unit std.

    Returns zeros when all rewards are identical (no learning signal).
    """
    r = torch.tensor(rewards, dtype=torch.float32)
    std = r.std()
    if std < 1e-8:
        return torch.zeros_like(r)
    return (r - r.mean()) / (std + 1e-8)


def get_per_token_logprobs(
    model: nn.Module,
    input_ids: torch.Tensor,
    response_start_idx: int,
    grad: bool = False,
) -> torch.Tensor:
    """log P(token_t | tokens_<t) for each token in the response slice."""
    if grad:
        logits = model(input_ids.unsqueeze(0)).logits
    else:
        with torch.no_grad():
            logits = model(input_ids.unsqueeze(0)).logits

    log_probs = F.log_softmax(logits[0], dim=-1)
    response_ids = input_ids[response_start_idx:]
    response_logprobs = log_probs[response_start_idx - 1 : -1]
    return response_logprobs.gather(dim=-1, index=response_ids.unsqueeze(-1)).squeeze(
        -1
    )


def compute_ratio(
    new_logprobs: torch.Tensor, old_logprobs: torch.Tensor
) -> torch.Tensor:
    return torch.exp(new_logprobs - old_logprobs)


def clipped_surrogate(ratio, advantage, epsilon: float = 0.2):
    unclipped = ratio * advantage
    clipped = torch.clamp(ratio, 1 - epsilon, 1 + epsilon) * advantage
    return torch.min(unclipped, clipped)


def per_token_kl(new_logprobs, ref_logprobs):
    """KL(π_θ || π_ref) per-token, DeepSeek formulation; always ≥ 0."""
    log_ratio = ref_logprobs - new_logprobs
    ratio = torch.exp(log_ratio)
    return ratio - log_ratio - 1


def grpo_loss(
    model,
    ref_model,
    prompt_ids,
    completions,
    old_logprobs,
    rewards,
    epsilon: float = 0.2,
    beta: float = 0.04,
):
    advantages = compute_group_advantages(rewards)
    total_loss = 0.0

    for i in range(len(completions)):
        full_ids = torch.cat([prompt_ids, completions[i]])
        response_start = len(prompt_ids)
        new_lp = get_per_token_logprobs(model, full_ids, response_start, grad=True)
        ref_lp = get_per_token_logprobs(ref_model, full_ids, response_start, grad=False)
        ratio = compute_ratio(new_lp, old_logprobs[i])
        surrogate = clipped_surrogate(ratio, advantages[i], epsilon)
        kl = per_token_kl(new_lp, ref_lp)
        completion_obj = (surrogate - beta * kl).mean()
        total_loss += completion_obj

    return -total_loss / len(completions)


class GRPOTrainer(Trainer):
    """Concept-only. The training loop is reserved for a future PR."""

    def __init__(self, config: GRPOConfig):
        self.config = config

    def train(self) -> tuple[PeftModelForCausalLM, PreTrainedTokenizerBase]:
        raise NotImplementedError("GRPOTrainer.train() not yet implemented")
