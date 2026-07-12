import math

import pytest
import torch

from src.train.grpo import compute_group_advantages, grpo_loss


def _lp(values: list[float], requires_grad: bool = False) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float32, requires_grad=requires_grad)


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


# --- grpo_loss (precomputed-logprob form) ---


def test_grpo_loss_is_zero_at_the_on_policy_start_point():
    """new == old (ratio 1) and new == ref (KL 0): each completion contributes
    exactly its advantage, and group advantages sum to zero by construction."""
    new = [_lp([-1.0, -2.0]), _lp([-0.5, -0.7, -0.9])]

    loss = grpo_loss(
        new_logprobs=new,
        old_logprobs=[t.clone() for t in new],
        ref_logprobs=[t.clone() for t in new],
        rewards=[1.0, 0.0],
    )

    assert loss.item() == pytest.approx(0.0, abs=1e-6)


def test_grpo_loss_beta_zero_removes_kl_and_positive_beta_penalizes():
    new = [_lp([-1.0]), _lp([-1.0])]
    ref = [_lp([-2.0]), _lp([-2.0])]  # policy drifted from reference -> KL > 0
    old = [t.clone() for t in new]
    rewards = [1.0, 0.0]

    loss_no_kl = grpo_loss(new, old, ref, rewards, beta=0.0)
    loss_kl = grpo_loss(new, old, ref, rewards, beta=0.1)

    assert loss_kl.item() > loss_no_kl.item()


def test_grpo_loss_clips_ratio_beyond_epsilon():
    """With positive advantage, pushing the ratio past 1+epsilon pays nothing:
    both variants land on the clipped surrogate, so the losses are identical."""
    old = [_lp([-1.0]), _lp([-1.0])]
    ref = [t.clone() for t in old]
    rewards = [1.0, 0.0]  # completion 0 gets the positive advantage
    at_clip = [_lp([-1.0 + math.log(1.3)]), _lp([-1.0])]
    past_clip = [_lp([-1.0 + math.log(1.5)]), _lp([-1.0])]

    loss_at = grpo_loss(at_clip, old, ref, rewards, epsilon=0.2, beta=0.0)
    loss_past = grpo_loss(past_clip, old, ref, rewards, epsilon=0.2, beta=0.0)

    assert loss_at.item() == pytest.approx(loss_past.item(), abs=1e-6)


def test_grpo_loss_gradient_flows_to_new_logprobs():
    new = [_lp([-1.0, -2.0], requires_grad=True), _lp([-0.5], requires_grad=True)]
    old = [t.detach().clone() for t in new]
    ref = [t.detach().clone() for t in new]

    loss = grpo_loss(new, old, ref, rewards=[1.0, 0.0])
    loss.backward()

    for t in new:
        assert t.grad is not None
        assert not torch.allclose(t.grad, torch.zeros_like(t.grad))
