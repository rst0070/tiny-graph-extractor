"""
SFT trainer — explicit PyTorch loop with QLoRA.
"""

import math
import os
import time
from pathlib import Path
import bitsandbytes as bnb

import torch
from torch.utils.data import DataLoader
from datasets import load_dataset as hf_load_dataset

from unsloth import FastLanguageModel
from peft.peft_model import PeftModelForCausalLM
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils_base import PreTrainedTokenizerBase
from transformers.processing_utils import ProcessorMixin

from src.dataset import SFTRebelDataset
from src.train.base import Trainer
from src.train.config import SFTConfig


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


class SFTTrainer(Trainer):
    def __init__(self, config: SFTConfig):
        self.config = config

        if config.wandb_project:
            import wandb

            os.system(f"wandb login {os.getenv('WANDB_API_KEY')}")
            wandb.init(project=config.wandb_project, config=config.model_dump())

        self.model, self.tokenizer = self._setup_model()
        self.train_loader = self._setup_dataset()
        self.optimizer = self._setup_optimizer()

        steps_per_epoch = len(self.train_loader) // config.gradient_accumulation_steps
        self.num_training_steps = steps_per_epoch * config.num_epochs
        self.scheduler = self._setup_scheduler()

    def train(self) -> tuple[PeftModelForCausalLM, PreTrainedTokenizerBase]:
        cfg = self.config
        self.model.train()
        global_step = 0
        accumulated_loss = 0.0

        for epoch in range(cfg.num_epochs):
            epoch_start = time.time()
            epoch_loss = 0.0
            num_batches = 0

            for batch_idx, batch in enumerate(self.train_loader):
                input_ids = batch["input_ids"].to(self.model.device)
                attention_mask = batch["attention_mask"].to(self.model.device)
                labels = batch["labels"].to(self.model.device)

                outputs = self.model.forward(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                loss = outputs.loss / cfg.gradient_accumulation_steps
                loss.backward()

                accumulated_loss += loss.item()
                epoch_loss += loss.item() * cfg.gradient_accumulation_steps
                num_batches += 1

                if (batch_idx + 1) % cfg.gradient_accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(
                        filter(lambda p: p.requires_grad, self.model.parameters()),
                        max_norm=1.0,
                    )
                    self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    global_step += 1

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
                                    + (batch_idx / len(self.train_loader)),
                                },
                                step=global_step,
                            )
                        accumulated_loss = 0.0

                    if global_step % cfg.save_every == 0:
                        self._save_model_step(global_step)

            avg_epoch_loss = epoch_loss / num_batches if num_batches > 0 else 0
            epoch_time = time.time() - epoch_start
            print(
                f"\nEpoch {epoch+1}/{cfg.num_epochs} | "
                f"Loss: {avg_epoch_loss:.4f} | "
                f"Time: {epoch_time:.0f}s\n"
            )
            if cfg.wandb_project:
                import wandb

                wandb.log(
                    {"train/loss": avg_epoch_loss, "train/epoch": epoch + 1},
                    step=global_step,
                )

        self._save_model_step(global_step)
        if cfg.wandb_project:
            import wandb

            wandb.finish()

        return self.model, self.tokenizer

    def _setup_model(
        self,
    ) -> tuple[PeftModelForCausalLM, PreTrainedTokenizerBase]:
        cfg = self.config
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=cfg.model_name,
            max_seq_length=cfg.max_seq_length,
            load_in_4bit=True,
            dtype=None,
        )
        assert isinstance(
            model, PreTrainedModel
        ), f"Model is {type(model)}, expected {PreTrainedModel}"
        assert (
            isinstance(tokenizer, PreTrainedTokenizerBase)
            or isinstance(tokenizer, ProcessorMixin)
        ), f"Tokenizer is {type(tokenizer)}, expected {PreTrainedTokenizerBase} or {ProcessorMixin}"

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

    def _setup_dataset(self) -> DataLoader:
        raw_dataset = hf_load_dataset("Babelscape/rebel-dataset", split="train")
        train_dataset = SFTRebelDataset(
            raw_dataset=raw_dataset,
            tokenizer=self.tokenizer,
            content_as_list=self.config.content_as_list,
            num_samples=self.config.num_train_samples,
        )
        pad_token_id = self.tokenizer.pad_token_id or self.tokenizer.eos_token_id
        return DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            collate_fn=lambda b: sft_collate(b, pad_token_id),
            drop_last=True,
        )

    def _setup_optimizer(self) -> torch.optim.Optimizer:
        try:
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

    def _save_model_step(self, global_step: int) -> None:
        output_dir = os.path.join(self.config.output_dir, f"step_{global_step}")
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        print(f"Saving to {output_dir}")
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)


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
