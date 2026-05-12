from src.train.batching import (
    EpochSchedule,
    MacroWindow,
    build_epoch_schedule,
)


def _make_lengths(
    n: int, length_fn=lambda i: 50 + (i % 10) * 30
) -> tuple[list[int], list[int]]:
    """Vary lengths deterministically; label_length is half of total."""
    total = [length_fn(i) for i in range(n)]
    label = [t // 2 for t in total]
    return total, label


def test_single_example_produces_single_batch_and_single_window():
    schedule = build_epoch_schedule(
        total_lengths=[10],
        label_lengths=[5],
        token_budget=100,
        min_examples_per_gradient_update=1,
        seed=42,
    )

    assert isinstance(schedule, EpochSchedule)
    assert schedule.batches == [[0]]
    assert len(schedule.windows) == 1
    assert schedule.windows[0] == MacroWindow(
        start_batch=0, end_batch=1, total_label_tokens=5
    )


def test_no_batch_exceeds_token_budget_under_padded_cost():
    """The packing rule is `len(batch) * max_len_in_batch <= token_budget`,
    which is the conservative worst-case after collation pads to batch max.
    No batch may exceed it -- otherwise a single forward could OOM the GPU."""
    total_lengths, label_lengths = _make_lengths(200)
    token_budget = 1000

    schedule = build_epoch_schedule(
        total_lengths=total_lengths,
        label_lengths=label_lengths,
        token_budget=token_budget,
        min_examples_per_gradient_update=16,
        seed=0,
    )

    for batch in schedule.batches:
        padded_cost = len(batch) * max(total_lengths[i] for i in batch)
        assert padded_cost <= token_budget, (
            f"batch {batch} costs {padded_cost} > budget {token_budget}"
        )


def test_oversized_example_is_emitted_as_solo_batch():
    """No truncation, no filtering: an example whose length alone exceeds
    the token budget is still scheduled, as its own B=1 batch. The OOM-retry
    path at runtime decides whether to skip it; the schedule never drops it."""
    # 4 normal-sized + 1 outlier that alone busts the budget.
    total_lengths = [50, 50, 50, 50, 5000]
    label_lengths = [25, 25, 25, 25, 2500]
    token_budget = 200  # easily fits 4-of-50; cannot fit the 5000.

    schedule = build_epoch_schedule(
        total_lengths=total_lengths,
        label_lengths=label_lengths,
        token_budget=token_budget,
        min_examples_per_gradient_update=1,
        seed=0,
    )

    solo_batches = [b for b in schedule.batches if b == [4]]
    assert len(solo_batches) == 1, (
        f"expected outlier index 4 as its own batch, got {schedule.batches}"
    )


def test_window_total_label_tokens_equals_sum_over_constituent_batches():
    """T_w is the divisor in the token-weighted loss accumulation; if it
    disagrees with the actual sum of label tokens in the window, the
    gradient scale at optimizer.step is wrong."""
    total_lengths, label_lengths = _make_lengths(150)
    schedule = build_epoch_schedule(
        total_lengths=total_lengths,
        label_lengths=label_lengths,
        token_budget=2000,
        min_examples_per_gradient_update=16,
        seed=7,
    )

    for window in schedule.windows:
        computed = sum(
            label_lengths[idx]
            for batch in schedule.batches[window.start_batch : window.end_batch]
            for idx in batch
        )
        assert window.total_label_tokens == computed


def test_every_emitted_window_meets_min_examples_threshold():
    """The optimizer-step trigger is data-driven: a window must contain at
    least `min_examples_per_gradient_update` examples. The trailing partial
    window (if cumulative < threshold) is dropped, consistent with drop_last."""
    total_lengths, label_lengths = _make_lengths(150)
    threshold = 16

    schedule = build_epoch_schedule(
        total_lengths=total_lengths,
        label_lengths=label_lengths,
        token_budget=2000,
        min_examples_per_gradient_update=threshold,
        seed=7,
    )

    for window in schedule.windows:
        examples_in_window = sum(
            len(b) for b in schedule.batches[window.start_batch : window.end_batch]
        )
        assert examples_in_window >= threshold


def test_trailing_partial_window_is_dropped():
    """A run with examples slightly under one full extra window's worth must
    drop the leftover batches -- they form no window and contribute no
    optimizer step."""
    # 20 examples of length 100, budget 600 -> max 6 per batch
    # (since (7+1) * 100 > 600 but 6 * 100 <= 600).
    # Batches sized 6,6,6,2. Threshold 12 -> one full window after 2 batches
    # (cum 12); remaining 8 examples are below threshold and dropped.
    n = 20
    total_lengths = [100] * n
    label_lengths = [50] * n
    schedule = build_epoch_schedule(
        total_lengths=total_lengths,
        label_lengths=label_lengths,
        token_budget=600,
        min_examples_per_gradient_update=12,
        seed=0,
    )

    examples_in_windows = sum(
        len(b)
        for w in schedule.windows
        for b in schedule.batches[w.start_batch : w.end_batch]
    )
    # Some batches may not belong to any window -- those are the dropped tail.
    assert examples_in_windows < n
    assert all(
        sum(
            len(b) for b in schedule.batches[w.start_batch : w.end_batch]
        )
        >= 12
        for w in schedule.windows
    )


def test_every_index_appears_exactly_once_across_all_batches():
    """No example is duplicated, no example is silently dropped from the
    schedule. (The trailing-window drop happens at the window layer, not
    the batch layer -- the batches list still covers every input index.)"""
    n = 137  # not a power of two, not divisible by num_buckets=8
    total_lengths, label_lengths = _make_lengths(n)

    schedule = build_epoch_schedule(
        total_lengths=total_lengths,
        label_lengths=label_lengths,
        token_budget=2000,
        min_examples_per_gradient_update=16,
        seed=3,
    )

    seen = [idx for batch in schedule.batches for idx in batch]
    assert sorted(seen) == list(range(n))


def test_same_seed_produces_identical_schedule():
    """Reproducibility: training runs at the same seed must produce the
    same gradient trajectory. Schedules drive that."""
    total_lengths, label_lengths = _make_lengths(100)
    kwargs = dict(
        total_lengths=total_lengths,
        label_lengths=label_lengths,
        token_budget=2000,
        min_examples_per_gradient_update=16,
        seed=11,
    )

    a = build_epoch_schedule(**kwargs)
    b = build_epoch_schedule(**kwargs)

    assert a.batches == b.batches
    assert a.windows == b.windows


def test_different_seed_produces_different_ordering():
    """Per-epoch shuffling is the whole point of bucketing+shuffle. Two
    different seeds must produce different batch orderings on non-trivial
    inputs -- otherwise the shuffle isn't doing anything."""
    total_lengths, label_lengths = _make_lengths(100)
    kwargs = dict(
        total_lengths=total_lengths,
        label_lengths=label_lengths,
        token_budget=2000,
        min_examples_per_gradient_update=16,
    )

    a = build_epoch_schedule(**kwargs, seed=1)
    b = build_epoch_schedule(**kwargs, seed=2)

    assert a.batches != b.batches
