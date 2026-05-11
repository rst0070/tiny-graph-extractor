from src.prompt import SYSTEM_PROMPT_MINIMAL, build_messages


def test_system_prompt_is_non_empty():
    assert isinstance(SYSTEM_PROMPT_MINIMAL, str)
    assert SYSTEM_PROMPT_MINIMAL.strip() != ""


def test_build_messages_string_content_returns_system_then_user_with_text_embedded():
    text = "Apple was founded by Steve Jobs."
    msgs = build_messages(text, content_as_list=False)

    assert len(msgs) == 2
    assert msgs[0] == {"role": "system", "content": SYSTEM_PROMPT_MINIMAL}
    assert msgs[1]["role"] == "user"
    assert isinstance(msgs[1]["content"], str)
    assert text in msgs[1]["content"]


def test_build_messages_list_content_wraps_each_role_in_typed_dict():
    text = "Apple was founded by Steve Jobs."
    msgs = build_messages(text, content_as_list=True)

    assert len(msgs) == 2

    assert msgs[0]["role"] == "system"
    assert msgs[0]["content"] == [{"type": "text", "text": SYSTEM_PROMPT_MINIMAL}]

    assert msgs[1]["role"] == "user"
    assert isinstance(msgs[1]["content"], list)
    assert len(msgs[1]["content"]) == 1
    assert msgs[1]["content"][0]["type"] == "text"
    assert text in msgs[1]["content"][0]["text"]


def test_build_messages_with_assistant_response_string_form_appends_third_message():
    text = "Apple was founded by Steve Jobs."
    response = '{"entities": ["Apple"], "relations": []}'

    msgs = build_messages(text, content_as_list=False, assistant_response=response)

    assert len(msgs) == 3
    assert msgs[2] == {"role": "assistant", "content": response}


def test_build_messages_with_assistant_response_list_form_wraps_assistant_content():
    text = "Apple was founded by Steve Jobs."
    response = '{"entities": ["Apple"], "relations": []}'

    msgs = build_messages(text, content_as_list=True, assistant_response=response)

    assert len(msgs) == 3
    assert msgs[2] == {
        "role": "assistant",
        "content": [{"type": "text", "text": response}],
    }


def test_build_messages_schema_variant_uses_schema_system_prompt():
    from src.prompt import SYSTEM_PROMPT_SCHEMA

    text = "Apple was founded by Steve Jobs."
    msgs = build_messages(text, content_as_list=False, prompt_variant="schema")

    assert len(msgs) == 2
    assert msgs[0] == {"role": "system", "content": SYSTEM_PROMPT_SCHEMA}
    assert msgs[1]["role"] == "user"
    assert text in msgs[1]["content"]


def test_build_messages_schema_examples_variant_inserts_few_shot_turns():
    """schema_examples variant produces:
        system, (user, assistant) x N few-shots, final user
    with each few-shot assistant message holding the example graph's to_response().
    """
    from src.prompt import (
        FEW_SHOT_EXAMPLES,
        SYSTEM_PROMPT_SCHEMA,
    )

    text = "Apple was founded by Steve Jobs."
    msgs = build_messages(
        text, content_as_list=False, prompt_variant="schema_examples"
    )

    n_few_shot = len(FEW_SHOT_EXAMPLES)
    # 1 system + N (user, assistant) + 1 final user
    assert len(msgs) == 1 + 2 * n_few_shot + 1

    assert msgs[0] == {"role": "system", "content": SYSTEM_PROMPT_SCHEMA}

    # Role sequence: system, then alternating user/assistant N times, then user.
    expected_roles = ["system"]
    for _ in range(n_few_shot):
        expected_roles.extend(["user", "assistant"])
    expected_roles.append("user")
    assert [m["role"] for m in msgs] == expected_roles

    # Each few-shot assistant message holds the example graph's to_response().
    for i, (ex_text, ex_graph) in enumerate(FEW_SHOT_EXAMPLES):
        user_msg = msgs[1 + 2 * i]
        assistant_msg = msgs[1 + 2 * i + 1]
        assert ex_text in user_msg["content"]
        assert assistant_msg["content"] == ex_graph.to_response()

    # Final user message embeds the real query text.
    assert text in msgs[-1]["content"]


def test_few_shot_examples_have_valid_graphs():
    """Each (text, Graph) example must be internally consistent: relations
    only reference entities that appear in the entities list, and the graph
    is non-trivial (at least one relation)."""
    from src.prompt import FEW_SHOT_EXAMPLES

    assert len(FEW_SHOT_EXAMPLES) >= 1

    for idx, (text, graph) in enumerate(FEW_SHOT_EXAMPLES):
        assert isinstance(text, str) and text.strip(), f"example {idx}: empty text"
        assert graph.relations, f"example {idx}: must have at least one relation"
        entities = set(graph.entities)
        for triplet in graph.relations:
            assert triplet.head in entities, (
                f"example {idx}: head {triplet.head!r} not in entities"
            )
            assert triplet.tail in entities, (
                f"example {idx}: tail {triplet.tail!r} not in entities"
            )
