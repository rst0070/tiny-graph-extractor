from datasets import Dataset as HfDataset

from src.dataset import GRPORebelDataset, SFTRebelDataset, render_source
from src.type import Graph, Triplet


def _titled_dataset() -> HfDataset:
    """REBEL rows whose subject lives only in the title (the 'he…' case)."""
    return HfDataset.from_list(
        [
            {
                "title": "Tove Jansson",
                "context": "She was a Finnish author.",
                "triplets": (
                    "<triplet> Tove Jansson <subj> Finland <obj> country of citizenship"
                ),
            },
        ]
    )


def test_sft_rebel_dataset_returns_input_ids_and_prompt_length(
    tokenizer, tiny_rebel_dataset
):
    ds = SFTRebelDataset(
        raw_dataset=tiny_rebel_dataset,
        tokenizer=tokenizer,
        content_as_list=False,
        num_samples=2,
    )

    item = ds[0]

    assert "input_ids" in item
    assert "prompt_length" in item
    assert isinstance(item["input_ids"], list)
    assert all(isinstance(t, int) for t in item["input_ids"])
    assert isinstance(item["prompt_length"], int)
    # The prompt portion is non-empty AND smaller than the full sequence
    # (assistant response tokens follow the prompt)
    assert 0 < item["prompt_length"] < len(item["input_ids"])


def test_sft_rebel_dataset_assistant_target_is_fenced_json(
    tokenizer, tiny_rebel_dataset
):
    """The assistant portion of the SFT sequence should be the fenced+indented
    JSON form (the canonical training target), not naked compact JSON."""
    ds = SFTRebelDataset(
        raw_dataset=tiny_rebel_dataset,
        tokenizer=tokenizer,
        content_as_list=False,
        num_samples=2,
    )

    item = ds[0]
    assistant_ids = item["input_ids"][item["prompt_length"] :]
    decoded = tokenizer.decode(assistant_ids, skip_special_tokens=True)

    assert "```json" in decoded
    assert "```" in decoded.rsplit("```json", 1)[1]  # closing fence present


def test_sft_precompute_lengths_matches_per_item_input_ids_and_label_span(
    tokenizer, tiny_rebel_dataset
):
    ds = SFTRebelDataset(
        raw_dataset=tiny_rebel_dataset,
        tokenizer=tokenizer,
        content_as_list=False,
        num_samples=2,
    )

    total_lengths, label_lengths = ds.precompute_lengths()

    assert len(total_lengths) == len(ds)
    assert len(label_lengths) == len(ds)
    for i in range(len(ds)):
        item = ds[i]
        assert total_lengths[i] == len(item["input_ids"])
        assert label_lengths[i] == len(item["input_ids"]) - item["prompt_length"]


def test_sft_precompute_lengths_warms_the_item_cache(tokenizer, tiny_rebel_dataset):
    """precompute_lengths is also the eager warmup pass — Epoch 1 should not
    re-tokenize. The cache must hold the actual returned objects after the call."""
    ds = SFTRebelDataset(
        raw_dataset=tiny_rebel_dataset,
        tokenizer=tokenizer,
        content_as_list=False,
        num_samples=2,
    )

    ds.precompute_lengths()
    # After the pre-pass, __getitem__ returns the *cached* object (identity, not equality).
    for i in range(len(ds)):
        assert ds[i] is ds.cache[i]


def test_sft_rebel_dataset_caches_items(tokenizer, tiny_rebel_dataset):
    ds = SFTRebelDataset(
        raw_dataset=tiny_rebel_dataset,
        tokenizer=tokenizer,
        content_as_list=False,
        num_samples=2,
    )

    first = ds[0]
    second = ds[0]

    # Cache returns the *same* object, not just an equal one
    assert first is second


def test_grpo_rebel_dataset_returns_prompt_ids_and_graph(tokenizer, tiny_rebel_dataset):
    ds = GRPORebelDataset(
        raw_dataset=tiny_rebel_dataset,
        tokenizer=tokenizer,
        content_as_list=False,
        num_samples=2,
    )

    item = ds[0]

    assert "prompt_ids" in item
    assert "gold_output" in item
    assert isinstance(item["prompt_ids"], list)
    assert all(isinstance(t, int) for t in item["prompt_ids"])
    assert isinstance(item["gold_output"], Graph)
    assert len(item["prompt_ids"]) > 0


def test_grpo_gold_output_matches_parsed_rebel(tokenizer, tiny_rebel_dataset):
    # num_samples=2 + seed=42 shuffle: not knowing the post-shuffle order,
    # we assert via set membership rather than positional access.
    ds = GRPORebelDataset(
        raw_dataset=tiny_rebel_dataset,
        tokenizer=tokenizer,
        content_as_list=False,
        num_samples=2,
    )

    seen_entity_sets = {tuple(ds[i]["gold_output"].entities) for i in range(len(ds))}

    assert ("Apple", "Steve Jobs") in seen_entity_sets
    assert ("Bill Gates", "Microsoft") in seen_entity_sets

    for i in range(len(ds)):
        g = ds[i]["gold_output"]
        # exactly one relation per fixture row
        assert len(g.relations) == 1
        assert g.relations[0].relation == "founded by"


def test_render_source_injects_title_when_context_lacks_subject():
    """When a gold endpoint is missing from context, the title must always be
    injected so the subject is recoverable — never the plain-context form."""
    import random

    gold = Graph(
        entities=["Tove Jansson", "Finland"],
        relations=[
            Triplet(
                head="Tove Jansson", relation="country of citizenship", tail="Finland"
            ),
        ],
    )
    for seed in range(50):
        source = render_source(
            "Tove Jansson", "She was a Finnish author.", gold, random.Random(seed)
        )
        assert "Tove Jansson" in source


def test_render_source_returns_plain_context_when_title_empty():
    import random

    gold = Graph(entities=["Apple", "Steve Jobs"], relations=[])
    source = render_source(
        "", "Apple was founded by Steve Jobs.", gold, random.Random(0)
    )
    assert source == "Apple was founded by Steve Jobs."


def test_render_source_is_deterministic_per_rng_seed():
    import random

    gold = Graph(
        entities=["Tove Jansson", "Finland"],
        relations=[
            Triplet(
                head="Tove Jansson", relation="country of citizenship", tail="Finland"
            ),
        ],
    )
    a = render_source("Tove Jansson", "She was Finnish.", gold, random.Random("x"))
    b = render_source("Tove Jansson", "She was Finnish.", gold, random.Random("x"))
    assert a == b


def test_sft_dataset_injects_title_into_prompt(tokenizer):
    ds = SFTRebelDataset(
        raw_dataset=_titled_dataset(),
        tokenizer=tokenizer,
        content_as_list=False,
        num_samples=1,
    )
    decoded = tokenizer.decode(ds[0]["input_ids"])
    assert "Tove Jansson" in decoded


def test_grpo_source_text_carries_title_and_matches_prompt(tokenizer):
    ds = GRPORebelDataset(
        raw_dataset=_titled_dataset(),
        tokenizer=tokenizer,
        content_as_list=False,
        num_samples=1,
    )
    item = ds[0]
    assert "Tove Jansson" in item["source_text"]
    # The reward's reference text must be exactly what the model was prompted with.
    decoded_prompt = tokenizer.decode(item["prompt_ids"])
    assert item["source_text"] in decoded_prompt


def test_set_epoch_clears_cache_and_can_change_format(tokenizer):
    ds = GRPORebelDataset(
        raw_dataset=_titled_dataset(),
        tokenizer=tokenizer,
        content_as_list=False,
        num_samples=1,
    )
    epoch0 = ds[0]
    assert 0 in ds.cache

    ds.set_epoch(1)
    assert ds.cache == {}  # cache invalidated on epoch change
    epoch1 = ds[0]

    # Both epochs still carry the essential title; formats rotate across epochs.
    assert "Tove Jansson" in epoch0["source_text"]
    assert "Tove Jansson" in epoch1["source_text"]


def test_render_source_rotates_format_across_epoch_seeds():
    """Across enough epochs, the same item should render in more than one
    format — that is the whole point of per-epoch rotation."""
    import random

    gold = Graph(
        entities=["Tove Jansson", "Finland"],
        relations=[
            Triplet(
                head="Tove Jansson", relation="country of citizenship", tail="Finland"
            ),
        ],
    )
    seen = {
        render_source(
            "Tove Jansson", "She was Finnish.", gold, random.Random(f"7:{epoch}")
        )
        for epoch in range(20)
    }
    assert len(seen) > 1
