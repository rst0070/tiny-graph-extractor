from src.type import Graph
from src.util import validate_graph
from unsloth import FastLanguageModel
from transformers.tokenization_utils_base import PreTrainedTokenizerBase
import json
import torch
import torch.nn.functional as F


def get_per_token_logprobs(model, input_ids, response_start_idx, grad=False):
    """
    Get log P(token_t | tokens_<t) for each token in the response.

    input_ids: [seq_len] — full sequence (prompt + response)
    response_start_idx: where the response begins
    """
    if not grad:
        with torch.no_grad():
            logits = model(input_ids.unsqueeze(0)).logits  # [1, seq_len, vocab]
    else:
        logits = model(input_ids.unsqueeze(0)).logits  # [1, seq_len, vocab]

    # logits[t] predicts token[t+1], so we shift
    # For token at position t, its log-prob comes from logits at position t-1
    log_probs = F.log_softmax(logits[0], dim=-1)  # [seq_len, vocab]

    response_ids = input_ids[response_start_idx:]  # the actual tokens
    response_logprobs = log_probs[response_start_idx - 1 : -1]  # shifted logits

    # gather the log-prob of each actual token
    token_logprobs = response_logprobs.gather(
        dim=-1, index=response_ids.unsqueeze(-1)
    ).squeeze(-1)  # [response_len]

    return token_logprobs


def compute_group_advantages(rewards):
    """
    rewards: [G] — scalar reward for each completion
    Returns: [G] — normalized advantages
    """
    rewards = torch.tensor(rewards, dtype=torch.float32)
    mean = rewards.mean()
    std = rewards.std()

    if std < 1e-8:  # all rewards identical → no learning signal
        return torch.zeros_like(rewards)

    advantages = (rewards - mean) / (std + 1e-8)
    return advantages


def compute_ratio(new_logprobs, old_logprobs):
    """
    Both are [response_len] tensors of per-token log-probs.
    """
    log_ratio = new_logprobs - old_logprobs  # log(new/old)
    ratio = torch.exp(log_ratio)  # new/old
    return ratio


def clipped_surrogate(ratio, advantage, epsilon=0.2):
    """
    ratio: [response_len] — per-token probability ratio
    advantage: scalar — same for all tokens in this completion
    """
    unclipped = ratio * advantage
    clipped = torch.clamp(ratio, 1 - epsilon, 1 + epsilon) * advantage
    return torch.min(unclipped, clipped)  # [response_len]


def per_token_kl(new_logprobs, ref_logprobs):
    """
    Both are [response_len].
    This is KL(π_θ || π_ref) using the DeepSeek formulation.
    """
    log_ratio = ref_logprobs - new_logprobs  # log(π_ref / π_θ)
    ratio = torch.exp(log_ratio)  # π_ref / π_θ
    kl = ratio - log_ratio - 1  # always ≥ 0
    return kl  # [response_len]


def grpo_loss(
    model,  # current policy π_θ (trainable)
    ref_model,  # frozen reference π_ref
    prompt_ids,  # [prompt_len]
    completions,  # list of G completions, each [response_len_i]
    old_logprobs,  # list of G tensors, each [response_len_i]
    rewards,  # list of G scalar rewards
    epsilon=0.2,
    beta=0.04,
):
    advantages = compute_group_advantages(rewards)  # [G]

    total_loss = 0.0

    for i in range(len(completions)):
        # Full sequence = prompt + completion
        full_ids = torch.cat([prompt_ids, completions[i]])
        response_start = len(prompt_ids)

        # Current policy log-probs (WITH gradient)
        new_lp = get_per_token_logprobs(
            model, full_ids, response_start, grad=True
        )  # [response_len_i]

        # Reference model log-probs (no gradient)
        ref_lp = get_per_token_logprobs(
            ref_model, full_ids, response_start, grad=False
        )  # [response_len_i]

        # Ratio: π_θ / π_θ_old
        ratio = compute_ratio(new_lp, old_logprobs[i])

        # Clipped surrogate
        surrogate = clipped_surrogate(ratio, advantages[i], epsilon)

        # KL penalty
        kl = per_token_kl(new_lp, ref_lp)

        # Per-token objective: surrogate - β * KL
        per_token_obj = surrogate - beta * kl

        # Average over tokens in this completion (the 1/|o_i| term)
        completion_obj = per_token_obj.mean()

        total_loss += completion_obj

    # Average over group (the 1/G term)
    # Negate because we MAXIMIZE the objective but optimizers MINIMIZE
    loss = -total_loss / len(completions)

    return loss


def train_grpo(
    model,
    ref_model,
    tokenizer,
    dataset,
    G=4,
    epsilon=0.2,
    beta=0.04,
    lr=5e-6,
    temperature=0.7,
    max_new_tokens=512,
):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    for example in dataset:
        prompt_ids = tokenizer.encode(example["prompt"], return_tensors="pt")[0]
        gold = example["gold_output"]

        # === Phase 1: Generate G completions (no gradient) ===
        model.eval()
        completions = []
        old_logprobs_list = []
        rewards = []

        for _ in range(G):
            with torch.no_grad():
                output = model.generate(
                    prompt_ids.unsqueeze(0),
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=temperature,
                )
            completion = output[0][len(prompt_ids) :]
            completions.append(completion)

            full_ids = torch.cat([prompt_ids, completion])
            old_lp = get_per_token_logprobs(model, full_ids, len(prompt_ids))
            old_logprobs_list.append(old_lp)

            pred_text = tokenizer.decode(completion, skip_special_tokens=True)
            reward = compute_reward(pred_text, gold)
            rewards.append(reward)

        # === Phase 2: Compute loss and update (with gradient) ===
        model.train()
        optimizer.zero_grad()

        loss = grpo_loss(
            model,
            ref_model,
            prompt_ids,
            completions,
            old_logprobs_list,
            rewards,
            epsilon=epsilon,
            beta=beta,
        )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()


def normalize(entity: str) -> str:
    pass


def compute_reward(pred_text: str, gold: Graph) -> float:
    try:
        pred = json.loads(pred_text)
        if not validate_graph(pred):
            return -1.0
    except json.JSONDecodeError:
        return -1.0

    pred_ents = set(normalize(e) for e in pred["entities"])
    gold_ents = set(normalize(e) for e in gold["entities"])

    ent_precision = len(pred_ents & gold_ents) / len(pred_ents) if pred_ents else 1.0
    ent_recall = len(pred_ents & gold_ents) / len(gold_ents) if gold_ents else 1.0

    pred_rels = set((r["head"], r["relation"], r["tail"]) for r in pred["relations"])
    gold_rels = set((r["head"], r["relation"], r["tail"]) for r in gold["relations"])

    rel_precision = len(pred_rels & gold_rels) / len(pred_rels) if pred_rels else 1.0
    rel_recall = len(pred_rels & gold_rels) / len(gold_rels) if gold_rels else 1.0

    # Weight recall higher since that's your bottleneck
    ent_score = 0.3 * ent_precision + 0.7 * ent_recall
    rel_score = 0.3 * rel_precision + 0.7 * rel_recall

    return 0.4 * ent_score + 0.6 * rel_score


class GRPOTrainer:
    def __init__(
        self, model: FastLanguageModel, tokenizer: PreTrainedTokenizerBase, gold: Graph
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.gold = gold

    def train(self):
        pass
