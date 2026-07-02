import pytest
import torch

from src.reward.reward import compute_reward as reward_compute_reward
from src.train.grpo import compute_group_advantages, compute_reward


def test_compute_reward_is_reexported_from_reward_module():
    """grpo.compute_reward is the reward module's function, not a reimplementation
    (design doc 3.1: `compute_reward` re-exported from `src.reward.reward`)."""
    assert compute_reward is reward_compute_reward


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
