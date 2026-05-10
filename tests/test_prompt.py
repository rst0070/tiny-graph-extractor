from src.prompt import SYSTEM_PROMPT, build_messages


def test_system_prompt_is_non_empty():
    assert isinstance(SYSTEM_PROMPT, str)
    assert SYSTEM_PROMPT.strip() != ""


def test_build_messages_string_content_returns_system_then_user_with_text_embedded():
    text = "Apple was founded by Steve Jobs."
    msgs = build_messages(text, content_as_list=False)

    assert len(msgs) == 2
    assert msgs[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert msgs[1]["role"] == "user"
    assert isinstance(msgs[1]["content"], str)
    assert text in msgs[1]["content"]


def test_build_messages_list_content_wraps_each_role_in_typed_dict():
    text = "Apple was founded by Steve Jobs."
    msgs = build_messages(text, content_as_list=True)

    assert len(msgs) == 2

    assert msgs[0]["role"] == "system"
    assert msgs[0]["content"] == [{"type": "text", "text": SYSTEM_PROMPT}]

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
