import pytest
from pydantic import ValidationError

from src.reward.type import RewardWeights
from src.train.config import GRPOConfig


VALID_GRPO_DICT = {
    "model_name": "unsloth/Qwen3.5-0.8B",
    "content_as_list": True,
    "max_seq_length": 4096,
    "lora_rank": 16,
    "lora_alpha": 16,
    "num_train_samples": 2000,
    "num_epochs": 1,
    "learning_rate": 1e-6,
}


def test_grpo_config_loads_valid_dict_and_applies_defaults():
    cfg = GRPOConfig(**VALID_GRPO_DICT)

    # Required fields preserved
    assert cfg.model_name == "unsloth/Qwen3.5-0.8B"
    assert cfg.max_seq_length == 4096
    assert cfg.lora_rank == 16
    assert cfg.learning_rate == 1e-6

    # Defaults applied for fields not in the dict
    assert cfg.warmup_steps == 50
    assert cfg.log_every == 10
    assert cfg.save_every == 200
    assert cfg.output_dir == "./model_output"
    assert cfg.wandb_project is None


def test_grpo_config_rejects_unknown_field():
    """A stale config carrying a removed field must fail loudly, not silently
    ignore it while using defaults for new ones."""
    legacy = {**VALID_GRPO_DICT, "token_budget": 4096}

    with pytest.raises(ValidationError) as exc_info:
        GRPOConfig(**legacy)

    assert "token_budget" in str(exc_info.value)


def test_grpo_config_raises_on_missing_required_field():
    incomplete = {k: v for k, v in VALID_GRPO_DICT.items() if k != "model_name"}

    with pytest.raises(ValidationError) as exc_info:
        GRPOConfig(**incomplete)

    assert "model_name" in str(exc_info.value)


def test_grpo_config_has_grpo_specific_defaults():
    cfg = GRPOConfig(**VALID_GRPO_DICT)

    assert cfg.beta == 0.04
    assert cfg.epsilon == 0.2
    assert cfg.group_size == 4
    assert cfg.temperature == 0.7
    assert cfg.max_new_tokens == 512
    assert isinstance(cfg.reward_weights, RewardWeights)
    assert cfg.reward_weights.w_relation_correctness == 0.35


def test_prompt_variant_defaults_to_minimal_and_accepts_valid_choice():
    assert GRPOConfig(**VALID_GRPO_DICT).prompt_variant == "minimal"
    assert (
        GRPOConfig(**VALID_GRPO_DICT, prompt_variant="schema").prompt_variant
        == "schema"
    )


def test_prompt_variant_rejects_unknown_value():
    with pytest.raises(ValidationError) as exc_info:
        GRPOConfig(**VALID_GRPO_DICT, prompt_variant="bogus")

    assert "prompt_variant" in str(exc_info.value)


def test_adapter_path_defaults_to_none_and_round_trips():
    assert GRPOConfig(**VALID_GRPO_DICT).adapter_path is None
    cfg = GRPOConfig(**VALID_GRPO_DICT, adapter_path="./outputs/grpo/step_400")
    assert cfg.adapter_path == "./outputs/grpo/step_400"


def test_grpo_config_accepts_reward_weights_override():
    cfg = GRPOConfig(
        **VALID_GRPO_DICT,
        beta=0.1,
        reward_weights={"w_structure": 0.2, "w_relation_correctness": 0.5},
    )

    assert cfg.beta == 0.1
    assert cfg.reward_weights.w_structure == 0.2
    assert cfg.reward_weights.w_relation_correctness == 0.5
    # Untouched defaults
    assert cfg.reward_weights.w_relation_coverage == 0.15
