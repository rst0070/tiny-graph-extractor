SYSTEM_PROMPT = (
    "You are a knowledge graph extraction assistant. "
    "Given a text, extract all entities and their relations as JSON. "
    "Output only valid JSON with no additional text."
)


def _wrap(text: str, as_list: bool) -> str | list[dict]:
    return [{"type": "text", "text": text}] if as_list else text


def build_messages(
    text: str,
    content_as_list: bool,
    assistant_response: str | None = None,
) -> list[dict]:
    user_text = f"Extract entities and relations from the following text:\n\n{text}"
    messages = [
        {"role": "system", "content": _wrap(SYSTEM_PROMPT, content_as_list)},
        {"role": "user", "content": _wrap(user_text, content_as_list)},
    ]
    if assistant_response is not None:
        messages.append(
            {"role": "assistant", "content": _wrap(assistant_response, content_as_list)}
        )
    return messages
