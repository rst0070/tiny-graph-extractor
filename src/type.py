from typing import TypedDict, List, Optional


class Triplet(TypedDict):
    """
    Triplet shows
    """

    head: str
    relation: str
    tail: str


class Graph(TypedDict):
    entities: List[str]
    triplets: List[Triplet]


class F1Metrics(TypedDict):
    precision: float
    recall: float
    f1: float


class GRPOConfig(TypedDict, total=False):
    # Model & architecture
    model_name: str
    max_seq_length: int
    lora_rank: int
    lora_alpha: int

    # Training loop
    num_train_samples: int
    num_epochs: int
    learning_rate: float
    batch_size: int
    gradient_accumulation_steps: int
    warmup_steps: int  # default: 50
    log_every: int  # default: 10
    save_every: int  # default: 200
    output_dir: str  # default: "./model_output"
    wandb_project: Optional[str]

    # Reward weights
    ent_precision_weight: float  # default: 0.3
    ent_recall_weight: float  # default: 0.7
    rel_precision_weight: float  # default: 0.3
    rel_recall_weight: float  # default: 0.7
    ent_score_weight: float  # default: 0.4
    rel_score_weight: float  # default: 0.6
