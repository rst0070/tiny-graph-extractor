"""
SFT trainer — explicit PyTorch loop with QLoRA.

Architecture: token-budget batching + OOM-retry. See
docs/26.05.12-train-robustness.md for the full design.
"""

import math
import os
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from datasets import load_dataset as hf_load_dataset

from peft.peft_model import PeftModelForCausalLM
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from src.dataset import SFTRebelDataset
from src.train.base import Trainer
from src.train.batching import (
    EpochSchedule,
    SchedulePlayback,
    build_epoch_schedule,
)
from src.train.config import SFTConfig
from src.util import load_unsloth_model


def sft_collate(batch: list[dict], pad_token_id: int) -> dict:
    """
    Pad a batch of variable-length sequences to the batch's max length.

    Returns a dict of torch tensors:
      input_ids:      padded token sequences
      attention_mask: 1 for real tokens, 0 for padding
      labels:         -100 for prompt + padding, real ids for assistant tokens
    """
    max_len = max(len(item["input_ids"]) for item in batch)

    input_ids = []
    attention_mask = []
    labels = []

    for item in batch:
        ids = item["input_ids"]
        prompt_len = item["prompt_length"]
        seq_len = len(ids)
        pad_len = max_len - seq_len

        input_ids.append(ids + [pad_token_id] * pad_len)
        attention_mask.append([1] * seq_len + [0] * pad_len)
        labels.append([-100] * prompt_len + ids[prompt_len:] + [-100] * pad_len)

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    if isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower():
        return True
    return False


class SFTTrainer(Trainer):
    def __init__(self, config: SFTConfig):
        self.config = config

        if config.wandb_project:
            import wandb

            os.system(f"wandb login {os.getenv('WANDB_API_KEY')}")
            wandb.init(project=config.wandb_project, config=config.model_dump())

        self.model, self.tokenizer = self._setup_model()
        self.dataset, total_lengths, label_lengths = self._setup_dataset()
        self.schedules = self._build_schedules(total_lengths, label_lengths)
        self.num_training_steps = sum(len(s.windows) for s in self.schedules)
        self.optimizer = self._setup_optimizer()
        self.scheduler = self._setup_scheduler()
        self.oom_skips_total = 0

        self._print_training_plan()

    def train(self) -> tuple[PeftModelForCausalLM, PreTrainedTokenizerBase]:
        cfg = self.config
        self.model.train()
        global_step = 0
        accumulated_loss = 0.0

        pad_token_id = self.tokenizer.pad_token_id or self.tokenizer.eos_token_id

        for epoch in range(cfg.num_epochs):
            epoch_start = time.time()
            self.dataset.set_epoch(epoch)
            schedule = self.schedules[epoch]
            loader = DataLoader(
                self.dataset,
                batch_sampler=SchedulePlayback(schedule.batches),
                collate_fn=lambda b: sft_collate(b, pad_token_id),
                num_workers=0,
            )
            batch_iter = iter(loader)

            for window in schedule.windows:
                window_loss = 0.0
                window_tokens = 0
                window_examples = 0
                for _ in range(window.end_batch - window.start_batch):
                    batch = next(batch_iter)
                    window_examples += batch["input_ids"].shape[0]
                    result = self._attempt_micro_step(batch, window.total_label_tokens)
                    if result is not None:
                        loss_value, tokens = result
                        window_loss += loss_value
                        window_tokens += tokens

                torch.nn.utils.clip_grad_norm_(
                    filter(lambda p: p.requires_grad, self.model.parameters()),
                    max_norm=1.0,
                )
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)
                global_step += 1

                accumulated_loss += window_loss

                if global_step % cfg.log_every == 0:
                    avg_loss = accumulated_loss / cfg.log_every
                    current_lr = self.scheduler.get_last_lr()[0]
                    elapsed = time.time() - epoch_start
                    print(
                        f"  Step {global_step}/{self.num_training_steps} | "
                        f"Loss: {avg_loss:.4f} | "
                        f"LR: {current_lr:.2e} | "
                        f"Time: {elapsed:.0f}s"
                    )
                    if cfg.wandb_project:
                        import wandb

                        wandb.log(
                            {
                                "train/loss": avg_loss,
                                "train/learning_rate": current_lr,
                                "train/epoch": epoch
                                + (global_step / self.num_training_steps),
                                "train/examples_in_update": window_examples,
                                "train/tokens_in_update": window_tokens,
                                "train/oom_skips_total": self.oom_skips_total,
                            },
                            step=global_step,
                        )
                    accumulated_loss = 0.0

                if global_step % cfg.save_every == 0:
                    self._save_model_step(global_step)

            epoch_time = time.time() - epoch_start
            print(f"\nEpoch {epoch + 1}/{cfg.num_epochs} | Time: {epoch_time:.0f}s\n")

        self._save_model_step(global_step)
        if cfg.wandb_project:
            import wandb

            wandb.finish()

        return self.model, self.tokenizer

    def _micro_step(self, batch: dict, total_window_tokens: int) -> tuple[float, int]:
        """One forward + backward with token-weighted loss. Returns
        (loss value for logging, label_tokens contributed)."""
        device = self.model.device
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        label_tokens = int((labels != -100).sum().item())

        outputs = self.model.forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        # Token-weighted accumulation: sum over the macro window collapses to
        # the true mean-per-token loss across the whole effective batch.
        loss = outputs.loss * (label_tokens / total_window_tokens)
        loss.backward()
        return loss.item(), label_tokens

    def _attempt_micro_step(
        self, batch: dict, total_window_tokens: int
    ) -> tuple[float, int] | None:
        """Wraps _micro_step with OOM-catch + recursive halving. Returns None
        if the example was skipped at B=1."""
        try:
            return self._micro_step(batch, total_window_tokens)
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if not _is_oom_error(exc):
                raise

            torch.cuda.empty_cache()

            batch_size = batch["input_ids"].shape[0]
            if batch_size == 1:
                self._log_oom_skip(batch)
                self.oom_skips_total += 1
                return None

            mid = batch_size // 2
            first = {k: v[:mid] for k, v in batch.items()}
            second = {k: v[mid:] for k, v in batch.items()}
            r1 = self._attempt_micro_step(first, total_window_tokens)
            r2 = self._attempt_micro_step(second, total_window_tokens)
            return _combine_micro_results(r1, r2)

    def _log_oom_skip(self, batch: dict) -> None:
        print(
            "  [OOM] skipping B=1 batch -- example exceeded VRAM budget; "
            f"label_tokens={int((batch['labels'] != -100).sum().item())}"
        )

    def _setup_model(
        self,
    ) -> tuple[PeftModelForCausalLM, PreTrainedTokenizerBase]:
        from unsloth import FastLanguageModel

        cfg = self.config
        model, tokenizer = load_unsloth_model(
            model_name=cfg.model_name,
            max_seq_length=cfg.max_seq_length,
            load_in_4bit=True,
            dtype=None,
        )

        model = FastLanguageModel.get_peft_model(
            model,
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

    def _setup_dataset(
        self,
    ) -> tuple[SFTRebelDataset, list[int], list[int]]:
        raw_dataset = hf_load_dataset("Babelscape/rebel-dataset", split="train")
        dataset = SFTRebelDataset(
            raw_dataset=raw_dataset,
            tokenizer=self.tokenizer,
            content_as_list=self.config.content_as_list,
            num_samples=self.config.num_train_samples,
            prompt_variant=self.config.prompt_variant,
        )
        print(f"Preparing dataset: tokenizing {len(dataset)} examples ...")
        total_lengths, label_lengths = dataset.precompute_lengths()
        return dataset, total_lengths, label_lengths

    def _build_schedules(
        self, total_lengths: list[int], label_lengths: list[int]
    ) -> list[EpochSchedule]:
        return [
            build_epoch_schedule(
                total_lengths=total_lengths,
                label_lengths=label_lengths,
                token_budget=self.config.token_budget,
                min_examples_per_gradient_update=(
                    self.config.min_examples_per_gradient_update
                ),
                seed=epoch,
            )
            for epoch in range(self.config.num_epochs)
        ]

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

    def _print_training_plan(self) -> None:
        print("Training plan:")
        print(f"  Token budget: {self.config.token_budget} tokens/forward")
        print(
            "  Min examples per gradient update: "
            f"{self.config.min_examples_per_gradient_update}"
        )
        total_examples = 0
        for i, schedule in enumerate(self.schedules):
            print(
                f"  Epoch {i}: {len(schedule.batches)} batches "
                f"-> {len(schedule.windows)} optimizer steps"
            )
            total_examples += sum(
                len(b)
                for w in schedule.windows
                for b in schedule.batches[w.start_batch : w.end_batch]
            )
        print(f"  Total optimizer steps: {self.num_training_steps}")
        print(f"  Estimated total examples seen: {total_examples:,}")
        print()

    def _save_model_step(self, global_step: int) -> None:
        output_dir = os.path.join(self.config.output_dir, f"step_{global_step}")
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        print(f"Saving to {output_dir}")
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)


def _combine_micro_results(
    r1: tuple[float, int] | None, r2: tuple[float, int] | None
) -> tuple[float, int] | None:
    if r1 is None and r2 is None:
        return None
    if r1 is None:
        return r2
    if r2 is None:
        return r1
    return r1[0] + r2[0], r1[1] + r2[1]


def main():
    import argparse

    import yaml

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to YAML config")
    args = parser.parse_args()

    with open(args.config) as f:
        data = yaml.safe_load(f)
    config = SFTConfig.model_validate(data)

    print("Config:")
    for k, v in config.model_dump().items():
        print(f"  {k}: {v}")
    print()

    trainer = SFTTrainer(config)
    trainer.train()


if __name__ == "__main__":
    main()
