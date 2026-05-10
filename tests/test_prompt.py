from src.prompt import SYSTEM_PROMPT, build_messages


def test_system_prompt_is_non_empty():
    assert isinstance(SYSTEM_PROMPT, str)
    assert SYSTEM_PROMPT.strip() != ""


def test_build_messages_returns_system_then_user_with_text_embedded():
    text = "Apple was founded by Steve Jobs."
    msgs = build_messages(text)

    assert len(msgs) == 2
    assert msgs[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert msgs[1]["role"] == "user"
    assert text in msgs[1]["content"]
