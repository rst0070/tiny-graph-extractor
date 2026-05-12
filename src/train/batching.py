"""
Length-bucketed, token-budgeted batching with macro-window grouping.

Two things this module does, separable from the trainer:

1. Pack dataset indices into batches under a token budget, with
   length-bucketed shuffling for randomness.
2. Group the resulting batches into macro windows -- contiguous spans of
   batches whose cumulative example count meets the configured threshold.
   Each macro window corresponds to one optimizer.step.

See docs/26.05.12-train-robustness.md for the full design.
"""

from dataclasses import dataclass
import random


@dataclass(frozen=True, slots=True)
class MacroWindow:
    start_batch: int           # inclusive
    end_batch: int             # exclusive
    total_label_tokens: int    # T_w -- sum of label_lengths over batches in the window


@dataclass(frozen=True, slots=True)
class EpochSchedule:
    batches: list[list[int]]   # batches[i] = dataset indices for batch i
    windows: list[MacroWindow]


def build_epoch_schedule(
    total_lengths: list[int],
    label_lengths: list[int],
    token_budget: int,
    min_examples_per_gradient_update: int,
    seed: int,
    num_buckets: int = 8,
) -> EpochSchedule:
    n = len(total_lengths)
    rng = random.Random(seed)

    # 1. Bucket indices by length quantile.
    order = sorted(range(n), key=lambda i: total_lengths[i])
    buckets: list[list[int]] = [[] for _ in range(num_buckets)]
    for rank, idx in enumerate(order):
        bucket_id = min(num_buckets - 1, rank * num_buckets // max(n, 1))
        buckets[bucket_id].append(idx)

    # 2. Shuffle within each bucket, then shuffle the bucket order.
    for b in buckets:
        rng.shuffle(b)
    rng.shuffle(buckets)

    # 3. Greedy-pack into batches under token_budget, respecting padded cost
    #    (len(batch) + 1) * max_len_in_batch <= budget.
    batches: list[list[int]] = []
    current: list[int] = []
    current_max = 0
    for bucket in buckets:
        for idx in bucket:
            new_max = max(current_max, total_lengths[idx])
            if current and (len(current) + 1) * new_max > token_budget:
                batches.append(current)
                current = [idx]
                current_max = total_lengths[idx]
            else:
                current.append(idx)
                current_max = new_max
    if current:
        batches.append(current)

    # 4. Group batches into macro windows by cumulative example count.
    #    Drop the trailing partial window (consistent with drop_last=True).
    windows: list[MacroWindow] = []
    win_start = 0
    win_examples = 0
    win_tokens = 0
    for i, batch in enumerate(batches):
        win_examples += len(batch)
        win_tokens += sum(label_lengths[idx] for idx in batch)
        if win_examples >= min_examples_per_gradient_update:
            windows.append(
                MacroWindow(
                    start_batch=win_start,
                    end_batch=i + 1,
                    total_label_tokens=win_tokens,
                )
            )
            win_start = i + 1
            win_examples = 0
            win_tokens = 0

    return EpochSchedule(batches=batches, windows=windows)


class SchedulePlayback:
    """torch BatchSampler that replays a precomputed list of batches.
    `DataLoader(dataset, batch_sampler=SchedulePlayback(schedule.batches), ...)`."""

    def __init__(self, batches: list[list[int]]):
        self.batches = batches

    def __iter__(self):
        return iter(self.batches)

    def __len__(self) -> int:
        return len(self.batches)
