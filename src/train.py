"""
Raw PyTorch Training Loop for LLM Fine-Tuning (QLoRA)
=====================================================

This script does the same thing as SFTTrainer, but with explicit
PyTorch code so you can see every step.

What SFTTrainer hides from you:
    1. Tokenizing + padding + creating attention masks
    2. Shifting labels for causal LM (the model predicts next token)
    3. Masking the loss so it only learns from assistant responses
    4. Gradient accumulation for simulating larger batches
    5. Learning rate scheduling
    6. Mixed precision (bf16) training

This script does all of that explicitly.
"""

import os
import json
import math
import time
import yaml
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from datasets import load_dataset as hf_load_dataset

from unsloth import FastLanguageModel

import wandb
from src.dataset import TripletExtractionDataset

from transformers.tokenization_utils_base import PreTrainedTokenizerBase
from transformers.modeling_utils import PreTrainedModel
from peft.peft_model import PeftModelForCausalLM


class Trainer:
    def __init__(self, config: dict):
        self.model_name = config["model_name"]
        self.max_seq_length = int(config["max_seq_length"])
        self.lora_rank = int(config["lora_rank"])
        self.lora_alpha = int(config["lora_alpha"])
        self.num_samples = int(config["num_train_samples"])
        self.num_epochs = int(config["num_epochs"])
        self.lr = float(config["learning_rate"])
        self.batch_size = int(config["batch_size"])
        self.grad_accum_steps = int(config["gradient_accumulation_steps"])
        self.warmup_steps = int(config.get("warmup_steps", 50))
        self.log_every = int(config.get("log_every", 10))
        self.output_dir = config.get("output_dir", "./model_output")

        # ---- Wandb ----
        self.wandb_project = config.get("wandb_project")
        if self.wandb_project:
            os.system(f"wandb login {os.getenv('WANDB_API_KEY')}")
            wandb.init(project=self.wandb_project, config=config)

        self.model, self.tokenizer = self._setup_model(
            model_name=self.model_name,
            max_seq_length=self.max_seq_length,
            lora_rank=self.lora_rank,
            lora_alpha=self.lora_alpha,
        )
        self.train_loader = self._setup_dataset(
            tokenizer=self.tokenizer,
            max_seq_length=self.max_seq_length,
            num_samples=self.num_samples,
            batch_size=self.batch_size,
        )
        self.optimizer = self._setup_optimizer(
            model=self.model,
            lr=self.lr,
        )

        num_optimizer_steps_per_epoch = len(self.train_loader) // self.grad_accum_steps
        self.num_training_steps = num_optimizer_steps_per_epoch * self.num_epochs
        self.scheduler = self._setup_scheduler(
            optimizer=self.optimizer,
            num_warmup_steps=self.warmup_steps,
            num_training_steps=self.num_training_steps,
        )

    def train(self) -> tuple[PeftModelForCausalLM, PreTrainedTokenizerBase]:
        self.model.train()
        global_step = 0
        accumulated_loss = 0.0
        for epoch in range(self.num_epochs):
            epoch_start = time.time()
            epoch_loss = 0.0
            num_batches = 0

            for batch_idx, batch in enumerate(self.train_loader):
                input_ids = batch["input_ids"].to(self.model.device)
                attention_mask = batch["attention_mask"].to(self.model.device)
                labels = batch["labels"].to(self.model.device)

                # ======== FORWARD PASS ========
                # The model computes:
                #   1. Embedding lookup: token ids → vectors
                #   2. Pass through all transformer layers (attention + MLP)
                #      - The frozen 4-bit weights do the heavy lifting
                #      - LoRA adapters add small corrections: output = W_frozen(x) + B(A(x))
                #   3. Project to vocabulary: hidden states → logits over all tokens
                #   4. CrossEntropyLoss(logits[:-1], labels[1:]), ignoring -100 labels
                outputs = self.model.forward(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                loss = outputs.loss

                # ======== GRADIENT ACCUMULATION ========
                # Divide loss so accumulated gradients equal one large-batch gradient
                # If grad_accum_steps=4, each mini-batch contributes 1/4 of the gradient
                loss = loss / self.grad_accum_steps

                # ======== BACKWARD PASS ========
                # PyTorch autograd computes ∂loss/∂param for every trainable param.
                # With QLoRA, only LoRA matrices (A and B) get gradients.
                # The 4-bit frozen weights have requires_grad=False.
                #
                # Gradient checkpointing ("unsloth" mode):
                # Instead of storing all intermediate activations in VRAM,
                # it recomputes them during backward. Trades compute for memory.
                loss.backward()

                accumulated_loss += loss.item()
                epoch_loss += loss.item() * self.grad_accum_steps
                num_batches += 1

                # ======== OPTIMIZER STEP ========
                # Only step after accumulating enough gradients
                if (batch_idx + 1) % self.grad_accum_steps == 0:
                    # Gradient clipping: if gradient norm > 1.0, scale it down.
                    # Prevents "exploding gradients" which can happen when
                    # the model sees an unusual example and produces huge loss.
                    torch.nn.utils.clip_grad_norm_(
                        filter(lambda p: p.requires_grad, self.model.parameters()),
                        max_norm=1.0,
                    )

                    # Update the LoRA weights: param = param - lr * gradient
                    # (Adam actually does something smarter with momentum
                    #  and adaptive per-parameter learning rates)
                    self.optimizer.step()

                    # Update learning rate according to schedule
                    self.scheduler.step()

                    # Reset gradients for next accumulation cycle
                    # set_to_none=True is slightly faster,
                    # see: https://pytorch.org/docs/stable/generated/torch.optim.Optimizer.zero_grad.html
                    self.optimizer.zero_grad(set_to_none=True)

                    global_step += 1

                    # ======== LOGGING ========
                    if global_step % self.log_every == 0:
                        avg_loss = accumulated_loss / self.log_every
                        current_lr = self.scheduler.get_last_lr()[0]
                        elapsed = time.time() - epoch_start

                        print(
                            f"  Step {global_step}/{self.num_training_steps} | "
                            f"Loss: {avg_loss:.4f} | "
                            f"LR: {current_lr:.2e} | "
                            f"Time: {elapsed:.0f}s"
                        )

                        if self.wandb_project:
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

            avg_epoch_loss = epoch_loss / num_batches if num_batches > 0 else 0
            epoch_time = time.time() - epoch_start
            print(
                f"\nEpoch {epoch+1}/{self.num_epochs} | "
                f"Loss: {avg_epoch_loss:.4f} | "
                f"Time: {epoch_time:.0f}s\n"
            )

            if self.wandb_project:
                wandb.log(
                    {
                        "train/loss": avg_epoch_loss,
                        "train/epoch": epoch + 1,
                    },
                    step=global_step,
                )

        # ======== SAVING ========
        print(f"Saving to {self.output_dir}")
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(self.output_dir)
        self.tokenizer.save_pretrained(self.output_dir)

        if self.wandb_project:
            wandb.finish()

        return self.model, self.tokenizer

    @staticmethod
    def _setup_model(
        model_name: str,
        max_seq_length: int,
        lora_rank: int,
        lora_alpha: int,
    ) -> tuple[PeftModelForCausalLM, PreTrainedTokenizerBase]:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_name,
            max_seq_length=max_seq_length,
            load_in_4bit=True,
            dtype=None,
        )

        assert isinstance(model, PreTrainedModel)
        assert isinstance(tokenizer, PreTrainedTokenizerBase)

        model = FastLanguageModel.get_peft_model(
            model,
            r=lora_rank,
            lora_alpha=lora_alpha,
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
            max_seq_length=max_seq_length,
        )

        assert isinstance(model, PeftModelForCausalLM)

        return model, tokenizer

    @staticmethod
    def _setup_dataset(
        tokenizer: PreTrainedTokenizerBase,
        max_seq_length: int,
        num_samples: int,
        batch_size: int,
    ) -> DataLoader:
        raw_dataset = hf_load_dataset("Babelscape/rebel-dataset", split="train")

        train_dataset = TripletExtractionDataset(
            raw_dataset=raw_dataset,
            tokenizer=tokenizer,
            max_seq_length=max_seq_length,
            num_samples=num_samples,
        )

        pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=lambda batch: Trainer._collate_fn(batch, pad_token_id),
            drop_last=True,
        )

        return train_loader

    @staticmethod
    def _collate_fn(batch, pad_token_id: int):
        """
        Collate function: pads a batch of variable-length sequences.

        Creates:
        - input_ids:      padded token sequences
        - attention_mask:  1 for real tokens, 0 for padding
        - labels:         -100 for prompt + padding, real ids for assistant part

        WHY LABELS = INPUT_IDS (for the assistant part)?
        In causal LM, the model predicts the NEXT token.
        The model's forward() internally does:
            loss = CrossEntropy(logits[:, :-1], labels[:, 1:])
        So label at position i teaches the model what token should come AFTER position i.
        We pass labels = input_ids and the model handles the shift.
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

            padded_ids = ids + [pad_token_id] * pad_len
            mask = [1] * seq_len + [0] * pad_len

            # -100 for prompt and padding, real token ids for assistant response
            label = [-100] * prompt_len + ids[prompt_len:] + [-100] * pad_len

            input_ids.append(padded_ids)
            attention_mask.append(mask)
            labels.append(label)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    @staticmethod
    def _setup_optimizer(
        model: PeftModelForCausalLM,
        lr: float,
    ) -> torch.optim.Optimizer:
        """
        AdamW with weight decay, 8-bit to save memory
        Why AdamW over SGD?
        Adam adapts the learning rate per-parameter based on gradient history.
        This is critical for LLMs because different layers need very different
        learning rates. SGD with a single LR would be too slow for some
        parameters and too fast for others.
        """
        try:
            import bitsandbytes as bnb

            optimizer = bnb.optim.AdamW8bit(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=lr,
                weight_decay=0.01,
            )
            print("Using 8-bit AdamW")
        except ImportError:
            optimizer = torch.optim.AdamW(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=lr,
                weight_decay=0.01,
            )
            print("Using standard AdamW")
        finally:
            return optimizer

    @staticmethod
    def _setup_scheduler(
        optimizer: torch.optim.Optimizer,
        num_warmup_steps: int,
        num_training_steps: int,
    ) -> torch.optim.lr_scheduler.LambdaLR:
        """
        LR schedule: linear warmup → cosine decay.

        Why warmup?
            At start, LoRA weights are random. High LR + random weights = unstable.
            Warmup gradually increases LR so the model stabilizes first.

        Why cosine decay?
            Smoothly reduces LR toward 0. Better than constant LR because
            early training needs big updates, late training needs fine adjustments.

            Step 0 → LR = 0         (warmup start)
            Step W → LR = max_lr    (warmup end, peak)
            Step N → LR ≈ 0         (training end)
        """

        def lr_lambda(current_step):
            if current_step < num_warmup_steps:
                return float(current_step) / float(max(1, num_warmup_steps))
            progress = float(current_step - num_warmup_steps) / float(
                max(1, num_training_steps - num_warmup_steps)
            )
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ============================================================
# TRAINING LOOP
# ============================================================


def run_test(model, tokenizer, test_sentences: list[str]):
    """Quick inference to verify the model works."""
    FastLanguageModel.for_inference(model)

    system_prompt = (
        "You are a knowledge graph extraction assistant. "
        "Given a text, extract all entities and their relations as JSON. "
        "Output only valid JSON with no additional text."
    )

    for sentence in test_sentences:
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"Extract entities and relations from the following text:\n\n{sentence}",
            },
        ]
        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                input_ids=inputs,
                max_new_tokens=512,
                temperature=0.1,
                do_sample=True,
            )

        generated = tokenizer.decode(
            outputs[0][inputs.shape[1] :], skip_special_tokens=True
        )

        print(f"\n{'='*60}")
        print(f"INPUT:  {sentence}")
        print(f"OUTPUT: {generated}")
        try:
            parsed = json.loads(generated)
            print(
                f"✓ Valid JSON: {len(parsed.get('entities', []))} entities, "
                f"{len(parsed.get('relations', []))} relations"
            )
        except json.JSONDecodeError:
            print("✗ Not valid JSON")

    model.train()


# ============================================================
# ENTRY POINT
# ============================================================


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to YAML config")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    print("Config:")
    for k, v in config.items():
        print(f"  {k}: {v}")
    print()

    trainer = Trainer(config)
    model, tokenizer = trainer.train()

    # ---- Quick sanity check ----
    test_sentences = [
        "Albert Einstein developed the theory of relativity while working at the University of Zurich in Switzerland.",
        "Apple Inc. was founded by Steve Jobs and Steve Wozniak in Cupertino, California in 1976.",
        "The Eiffel Tower, designed by Gustave Eiffel, is located in Paris and was completed in 1889.",
    ]
    run_test(model, tokenizer, test_sentences)


if __name__ == "__main__":
    main()
