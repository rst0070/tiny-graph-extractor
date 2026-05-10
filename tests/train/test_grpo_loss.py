import pytest
import torch

from src.train.grpo import compute_group_advantages, compute_reward
from src.type import Graph, Triplet


def test_compute_reward_returns_minus_one_on_malformed_json():
    gold = Graph(
        entities=["Apple", "Steve Jobs"],
        relations=[Triplet(head="Apple", relation="founded_by", tail="Steve Jobs")],
    )

    assert compute_reward("not json at all", gold) == -1.0
    assert compute_reward("{broken", gold) == -1.0
    assert compute_reward("", gold) == -1.0


def test_compute_reward_perfect_match_returns_one():
    gold = Graph(
        entities=["Apple", "Steve Jobs"],
        relations=[Triplet(head="Apple", relation="founded_by", tail="Steve Jobs")],
    )
    pred_text = gold.to_json()

    score = compute_reward(pred_text, gold)

    # Perfect match: both ent and rel components are precision=recall=1, so the
    # whole weighted sum is 1.0 regardless of the specific weight choices
    # (as long as they sum to 1 within each tier).
    assert score == 1.0


def test_compute_group_advantages_normalizes_to_zero_mean():
    rewards = [1.0, 0.5, 0.0, -1.0]

    advantages = compute_group_advantages(rewards)

    assert advantages.shape == (4,)
    assert advantages.mean().item() == pytest.approx(0.0, abs=1e-6)


def test_compute_group_advantages_returns_zeros_when_all_rewards_equal():
    rewards = [0.5, 0.5, 0.5, 0.5]

    advantages = compute_group_advantages(rewards)

    # No learning signal when std is zero
    assert torch.allclose(advantages, torch.zeros(4))
