from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class BaseTrainerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Model & architecture
    model_name: str
    max_seq_length: int
    lora_rank: int
    lora_alpha: int
    content_as_list: bool

    # Training loop
    num_train_samples: int
    num_epochs: int
    learning_rate: float
    token_budget: int
    min_examples_per_gradient_update: int
    warmup_steps: int = 50
    log_every: int = 10
    save_every: int = 200
    output_dir: str = "./model_output"
    wandb_project: Optional[str] = None


class SFTConfig(BaseTrainerConfig):
    pass


class RewardWeights(BaseModel):
    """Per-component weights used by GRPO's reward function."""

    ent_precision: float = 0.3
    ent_recall: float = 0.7
    rel_precision: float = 0.3
    rel_recall: float = 0.7
    ent_score: float = 0.4
    rel_score: float = 0.6


class GRPOConfig(BaseTrainerConfig):
    beta: float = 0.04
    epsilon: float = 0.2
    group_size: int = 4
    temperature: float = 0.7
    max_new_tokens: int = 512
    reward_weights: RewardWeights = Field(default_factory=RewardWeights)
