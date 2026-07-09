import pytest
import torch

from src.train.grpo import compute_group_advantages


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
