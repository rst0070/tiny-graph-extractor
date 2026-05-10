SYSTEM_PROMPT = (
    "You are a knowledge graph extraction assistant. "
    "Given a text, extract all entities and their relations as JSON. "
    "Output only valid JSON with no additional text."
)


def build_messages(text: str) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Extract entities and relations from the following text:\n\n{text}",
        },
    ]
