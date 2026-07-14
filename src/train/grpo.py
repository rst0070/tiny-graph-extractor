"""
GRPO trainer — on-policy loop over the reference-free reward.

Design: docs/plan/26.07.12-grpo-training-loop.md. One prompt per optimizer
step; the reference policy is the same model with LoRA adapters disabled,
so `grpo_loss` takes precomputed logprob tensors instead of model handles.
"""

import os
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset as hf_load_dataset

from peft.peft_model import PeftModelForCausalLM
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from src.dataset import GRPORebelDataset
from src.reward.reward import DeBERTaNLIScorer, compute_reward
from src.reward.type import NLIScorer, RewardScore, RewardWeights
from src.train.base import Trainer
from src.train.config import GRPOConfig
from src.util import extract_json

REWARD_COMPONENTS = (
    "structure",
    "entity_dedup",
    "relation_dedup",
    "entity_grounding",
    "relation_grounding",
    "relation_correctness",
    "relation_coverage",
)


# --- loss math (model-free, unit-tested) ------------------------------------ #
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

    log_probs = F.log_softmax(logits[0].float(), dim=-1)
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
    new_logprobs: list[torch.Tensor],
    old_logprobs: list[torch.Tensor],
    ref_logprobs: list[torch.Tensor],
    rewards: list[float],
    epsilon: float = 0.2,
    beta: float = 0.04,
) -> torch.Tensor:
    """Negative GRPO objective over one group of completions.

    Takes precomputed per-token logprob tensors (one per completion, variable
    length) rather than model handles: with LoRA the reference policy is the
    same model with adapters disabled, so the caller owns all forwards and
    the loss stays pure tensor math.
    """
    advantages = compute_group_advantages(rewards)
    total = torch.zeros((), device=new_logprobs[0].device)

    for i in range(len(new_logprobs)):
        ratio = compute_ratio(new_logprobs[i], old_logprobs[i])
        surrogate = clipped_surrogate(ratio, advantages[i].item(), epsilon)
        kl = per_token_kl(new_logprobs[i], ref_logprobs[i])
        total = total + (surrogate - beta * kl).mean()

    return -total / len(new_logprobs)


# --- reward wiring ----------------------------------------------------------- #
def score_completion(
    completion_text: str,
    source_text: str,
    *,
    nli: NLIScorer,
    weights: RewardWeights | None = None,
    n_expected_relations: int | None = None,
) -> RewardScore:
    """Reward for one decoded completion.

    `extract_json` gives training the same lenience toward code fences that
    the eval extractors apply, so the structure gate punishes broken JSON,
    not formatting the eval side would have forgiven.
    """
    return compute_reward(
        extract_json(completion_text),
        source_text,
        nli=nli,
        weights=weights,
        n_expected_relations=n_expected_relations,
    )


# --- trainer ------------------------------------------------------------------ #
class GRPOTrainer(Trainer):
    def __init__(self, config: GRPOConfig):
        self.config = config

        if config.wandb_project:
            import wandb

            os.system(f"wandb login {os.getenv('WANDB_API_KEY')}")
            wandb.init(project=config.wandb_project, config=config.model_dump())

        self.model, self.tokenizer = self._setup_model()
        self.dataset = self._setup_dataset()
        self.nli = DeBERTaNLIScorer(device=config.nli_device)
        self.num_training_steps = len(self.dataset) * config.num_epochs
        self.optimizer = self._setup_optimizer()
        self.scheduler = self._setup_scheduler()
        self.skipped_steps_total = 0

    def train(self) -> tuple[PeftModelForCausalLM, PreTrainedTokenizerBase]:
        cfg = self.config
        global_step = 0
        log = _WindowStats()

        for epoch in range(cfg.num_epochs):
            epoch_start = time.time()
            self.dataset.set_epoch(epoch)
            order = list(range(len(self.dataset)))
            random.Random(epoch).shuffle(order)

            for idx in order:
                item = self.dataset[idx]
                prompt_ids = torch.tensor(
                    item["prompt_ids"], dtype=torch.long, device=self.model.device
                )

                completions = self._generate_group(prompt_ids)
                scores = [
                    score_completion(
                        self.tokenizer.decode(c, skip_special_tokens=True),
                        item["source_text"],
                        nli=self.nli,
                        weights=cfg.reward_weights,
                        n_expected_relations=len(item["gold_output"].relations),
                    )
                    for c in completions
                ]
                rewards = [s.total_score for s in scores]

                global_step += 1
                log.add_rewards(scores, completions)

                # Identical rewards normalize to zero advantages -- no signal.
                if max(rewards) - min(rewards) < 1e-8:
                    self.skipped_steps_total += 1
                else:
                    loss, mean_kl = self._optimize_step(
                        prompt_ids, completions, rewards
                    )
                    log.add_update(loss, mean_kl)

                if global_step % cfg.log_every == 0:
                    self._log(log, global_step, epoch, epoch_start)
                    log = _WindowStats()

                if global_step % cfg.save_every == 0:
                    self._save_model_step(global_step)

            epoch_time = time.time() - epoch_start
            print(f"\nEpoch {epoch + 1}/{cfg.num_epochs} | Time: {epoch_time:.0f}s\n")

        self._save_model_step(global_step)
        if cfg.wandb_project:
            import wandb

            wandb.finish()

        return self.model, self.tokenizer

    # --- one optimizer step over a scored group --- #
    def _optimize_step(
        self,
        prompt_ids: torch.Tensor,
        completions: list[torch.Tensor],
        rewards: list[float],
    ) -> tuple[float, float]:
        cfg = self.config
        prompt_len = prompt_ids.shape[0]

        new_lps: list[torch.Tensor] = []
        old_lps: list[torch.Tensor] = []
        ref_lps: list[torch.Tensor] = []
        for completion in completions:
            full_ids = torch.cat([prompt_ids, completion])
            new_lp = get_per_token_logprobs(self.model, full_ids, prompt_len, grad=True)
            with self.model.disable_adapter():
                ref_lp = get_per_token_logprobs(
                    self.model, full_ids, prompt_len, grad=False
                )
            new_lps.append(new_lp)
            # Strictly on-policy (one update per rollout): the rollout policy
            # IS the current policy, so old logprobs are the detached new ones
            # and the clip is an inert safety net.
            old_lps.append(new_lp.detach())
            ref_lps.append(ref_lp)

        loss = grpo_loss(
            new_lps, old_lps, ref_lps, rewards, epsilon=cfg.epsilon, beta=cfg.beta
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            max_norm=1.0,
        )
        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)

        with torch.no_grad():
            mean_kl = float(
                sum(
                    per_token_kl(n.detach(), r).mean() for n, r in zip(new_lps, ref_lps)
                )
                / len(new_lps)
            )
        return loss.item(), mean_kl

    # --- rollout --- #
    def _generate_group(self, prompt_ids: torch.Tensor) -> list[torch.Tensor]:
        from unsloth import FastLanguageModel

        cfg = self.config
        FastLanguageModel.for_inference(self.model)
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=prompt_ids.unsqueeze(0),
                do_sample=True,
                temperature=cfg.temperature,
                max_new_tokens=cfg.max_new_tokens,
                num_return_sequences=cfg.group_size,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )
        FastLanguageModel.for_training(self.model)

        prompt_len = prompt_ids.shape[0]
        return [self._trim_completion(seq[prompt_len:]) for seq in outputs]

    def _trim_completion(self, tokens: torch.Tensor) -> torch.Tensor:
        """Cut right after the first EOS: everything past it is generate()'s
        right-padding, which must not receive gradient."""
        eos_positions = (tokens == self.tokenizer.eos_token_id).nonzero()
        if len(eos_positions) > 0:
            return tokens[: int(eos_positions[0, 0]) + 1]
        return tokens

    # --- logging --- #
    def _log(
        self, log: "_WindowStats", global_step: int, epoch: int, epoch_start: float
    ) -> None:
        cfg = self.config
        elapsed = time.time() - epoch_start
        print(
            f"  Step {global_step}/{self.num_training_steps} | "
            f"Reward: {log.mean_reward():.3f} | "
            f"Loss: {log.mean_loss():.4f} | "
            f"KL: {log.mean_kl():.4f} | "
            f"Parse fail: {log.parse_failure_rate():.0%} | "
            f"Skipped: {self.skipped_steps_total} | "
            f"Time: {elapsed:.0f}s"
        )
        if cfg.wandb_project:
            import wandb

            payload = {
                "train/loss": log.mean_loss(),
                "train/mean_kl": log.mean_kl(),
                "train/learning_rate": self.scheduler.get_last_lr()[0],
                "train/epoch": epoch + (global_step / self.num_training_steps),
                "train/skipped_steps_total": self.skipped_steps_total,
                "reward/total": log.mean_reward(),
                "reward/parse_failure_rate": log.parse_failure_rate(),
                "reward/completion_tokens": log.mean_completion_tokens(),
                **{
                    f"reward/{name}": value
                    for name, value in log.component_means().items()
                },
            }
            wandb.log(payload, step=global_step)

    # --- setup (mirrors SFTTrainer) --- #
    def _setup_model(
        self,
    ) -> tuple[PeftModelForCausalLM, PreTrainedTokenizerBase]:
        from unsloth import FastLanguageModel

        from src.util import load_unsloth_model

        cfg = self.config
        base, tokenizer = load_unsloth_model(
            model_name=cfg.model_name,
            max_seq_length=cfg.max_seq_length,
            load_in_4bit=True,
            dtype=None,
        )

        if cfg.adapter_path:
            model = self._load_saved_adapter(base)
        else:
            model = FastLanguageModel.get_peft_model(
                base,
                r=cfg.lora_rank,
                lora_alpha=cfg.lora_alpha,
                lora_dropout=0,
                target_modules=[
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                ],
                bias="none",
                use_gradient_checkpointing="unsloth",
                random_state=42,
                max_seq_length=cfg.max_seq_length,
            )
        assert isinstance(model, PeftModelForCausalLM)
        return model, tokenizer

    def _load_saved_adapter(self, base) -> PeftModelForCausalLM:
        """Continue-train a saved LoRA adapter; rank/alpha come from its
        adapter_config.json, so config lora_rank/lora_alpha are unused here."""
        from peft import PeftModel

        print(f"Loading saved adapter from {self.config.adapter_path}")
        # is_trainable=True: without it the loaded adapter params stay frozen
        # (the inference path in src/eval/finetuned.py loads without it).
        model = PeftModel.from_pretrained(
            base, self.config.adapter_path, is_trainable=True
        )
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
        return model

    def _setup_dataset(self) -> GRPORebelDataset:
        raw_dataset = hf_load_dataset(
            "Babelscape/rebel-dataset", split="train", trust_remote_code=True
        )
        return GRPORebelDataset(
            raw_dataset=raw_dataset,
            tokenizer=self.tokenizer,
            content_as_list=self.config.content_as_list,
            num_samples=self.config.num_train_samples,
            offset=self.config.sample_offset,
            prompt_variant=self.config.prompt_variant,
        )

    def _setup_optimizer(self) -> torch.optim.Optimizer:
        try:
            import bitsandbytes as bnb

            optimizer = bnb.optim.AdamW8bit(
                filter(lambda p: p.requires_grad, self.model.parameters()),
                lr=self.config.learning_rate,
                weight_decay=0.01,
            )
            print("Using 8-bit AdamW")
        except ImportError:
            optimizer = torch.optim.AdamW(
                filter(lambda p: p.requires_grad, self.model.parameters()),
                lr=self.config.learning_rate,
                weight_decay=0.01,
            )
            print("Using standard AdamW")
        return optimizer

    def _setup_scheduler(self) -> torch.optim.lr_scheduler.LambdaLR:
        import math

        num_warmup = self.config.warmup_steps
        num_total = self.num_training_steps

        def lr_lambda(current_step):
            if current_step < num_warmup:
                return float(current_step) / float(max(1, num_warmup))
            progress = float(current_step - num_warmup) / float(
                max(1, num_total - num_warmup)
            )
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

        return torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)

    def _save_model_step(self, global_step: int) -> None:
        output_dir = os.path.join(self.config.output_dir, f"step_{global_step}")
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        print(f"Saving to {output_dir}")
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)


class _WindowStats:
    """Accumulates reward/loss statistics between log flushes."""

    def __init__(self) -> None:
        self.rewards: list[float] = []
        self.parse_failures = 0
        self.completion_tokens = 0
        self.n_completions = 0
        self.component_sums: dict[str, float] = dict.fromkeys(REWARD_COMPONENTS, 0.0)
        self.component_counts: dict[str, int] = dict.fromkeys(REWARD_COMPONENTS, 0)
        self.losses: list[float] = []
        self.kls: list[float] = []

    def add_rewards(
        self, scores: list[RewardScore], completions: list[torch.Tensor]
    ) -> None:
        for score in scores:
            self.rewards.append(score.total_score)
            for name in REWARD_COMPONENTS:
                value = getattr(score, name)
                if value is None:  # structure-gate sentinel
                    continue
                self.component_sums[name] += value
                self.component_counts[name] += 1
            if score.structure is None:
                self.parse_failures += 1
        self.completion_tokens += sum(len(c) for c in completions)
        self.n_completions += len(completions)

    def add_update(self, loss: float, kl: float) -> None:
        self.losses.append(loss)
        self.kls.append(kl)

    def mean_reward(self) -> float:
        return sum(self.rewards) / len(self.rewards) if self.rewards else 0.0

    def mean_loss(self) -> float:
        return sum(self.losses) / len(self.losses) if self.losses else 0.0

    def mean_kl(self) -> float:
        return sum(self.kls) / len(self.kls) if self.kls else 0.0

    def parse_failure_rate(self) -> float:
        return self.parse_failures / len(self.rewards) if self.rewards else 0.0

    def mean_completion_tokens(self) -> float:
        return (
            self.completion_tokens / self.n_completions if self.n_completions else 0.0
        )

    def component_means(self) -> dict[str, float]:
        return {
            name: self.component_sums[name] / self.component_counts[name]
            for name in REWARD_COMPONENTS
            if self.component_counts[name] > 0
        }


def main():
    import argparse

    import yaml

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to YAML config")
    args = parser.parse_args()

    with open(args.config) as f:
        data = yaml.safe_load(f)
    config = GRPOConfig.model_validate(data)

    print("Config:")
    for k, v in config.model_dump().items():
        print(f"  {k}: {v}")
    print()

    trainer = GRPOTrainer(config)
    trainer.train()


if __name__ == "__main__":
    main()
