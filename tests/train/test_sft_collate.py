from src.train.sft import sft_collate


def test_sft_collate_pads_to_batch_max_len():
    batch = [
        {"input_ids": [1, 2, 3], "prompt_length": 1},
        {"input_ids": [4, 5], "prompt_length": 1},
        {"input_ids": [6, 7, 8, 9], "prompt_length": 2},
    ]

    result = sft_collate(batch, pad_token_id=0)

    assert result["input_ids"].shape == (3, 4)
    assert result["input_ids"].tolist() == [
        [1, 2, 3, 0],
        [4, 5, 0, 0],
        [6, 7, 8, 9],
    ]


def test_sft_collate_attention_mask_marks_real_vs_padding():
    batch = [
        {"input_ids": [1, 2, 3], "prompt_length": 1},
        {"input_ids": [4, 5], "prompt_length": 1},
    ]

    result = sft_collate(batch, pad_token_id=0)

    assert result["attention_mask"].tolist() == [
        [1, 1, 1],
        [1, 1, 0],
    ]


def test_sft_collate_labels_mask_prompt_and_padding():
    # Sequence layout: [prompt..., assistant...]
    # prompt_length marks the boundary.
    batch = [
        # 2 prompt tokens (10, 11), 2 assistant tokens (20, 21)
        {"input_ids": [10, 11, 20, 21], "prompt_length": 2},
        # 1 prompt token (12), 2 assistant tokens (22, 23) — pads to length 4
        {"input_ids": [12, 22, 23], "prompt_length": 1},
    ]

    result = sft_collate(batch, pad_token_id=0)

    assert result["labels"].tolist() == [
        [-100, -100, 20, 21],   # prompt masked, assistant visible
        [-100, 22, 23, -100],   # prompt masked, assistant visible, padding masked
    ]
