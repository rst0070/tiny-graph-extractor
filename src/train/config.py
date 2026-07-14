from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from src.prompt import PromptVariant
from src.reward.type import RewardWeights


class BaseTrainerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Model & architecture
    model_name: str
    max_seq_length: int
    lora_rank: int
    lora_alpha: int
    content_as_list: bool
    prompt_variant: PromptVariant = "minimal"

    # Training loop
    num_train_samples: int
    # Skip this many samples of the shuffled set before selecting num_train_samples,
    # so a continuation run can train on a slice disjoint from an earlier run.
    sample_offset: int = 0
    num_epochs: int
    learning_rate: float
    warmup_steps: int = 50
    log_every: int = 10
    save_every: int = 200
    output_dir: str = "./model_output"
    wandb_project: Optional[str] = None


class GRPOConfig(BaseTrainerConfig):
    beta: float = 0.04
    epsilon: float = 0.2
    group_size: int = 4
    temperature: float = 0.7
    max_new_tokens: int = 512
    reward_weights: RewardWeights = Field(default_factory=RewardWeights)
    # None = same auto-detection as the policy; "cpu" when both don't fit one GPU.
    nli_device: Optional[str] = None
    # Load and continue-training this saved LoRA adapter dir instead of
    # attaching fresh adapters. None = fresh adapters from lora_rank/lora_alpha.
    adapter_path: Optional[str] = None
