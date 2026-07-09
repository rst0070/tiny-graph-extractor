from typing import Literal

from src.type import Graph, Triplet


PromptVariant = Literal["minimal", "schema", "schema_examples"]


SYSTEM_PROMPT_MINIMAL = (
    "You are a knowledge graph extraction assistant. "
    "Given a text, extract all entities and their relations as JSON. "
    "Output only valid JSON with no additional text."
)


SYSTEM_PROMPT_SCHEMA = (
    "You are a knowledge graph extraction assistant.\n\n"
    "Given a text, extract entities and their relations. Output a single "
    "fenced JSON code block with this schema:\n"
    '- "entities": list of unique entity strings mentioned in the text\n'
    '- "relations": list of objects, each with "head", "relation", "tail" '
    "(all strings)\n\n"
    'Every entity referenced in a relation must appear in the "entities" list. '
    "Do not include dates or numerical values as entities. "
    "Output only the fenced JSON code block — no other text, preamble, or "
    "explanation."
)


FEW_SHOT_EXAMPLES: list[tuple[str, Graph]] = [
    (
        "Galileo Galilei was an Italian astronomer. He improved the telescope "
        "and discovered four moons of Jupiter.",
        Graph(
            entities=["Galileo Galilei", "telescope", "Jupiter"],
            relations=[
                Triplet(
                    head="Galileo Galilei",
                    relation="improved",
                    tail="telescope",
                ),
                Triplet(
                    head="Galileo Galilei",
                    relation="discovered four moons of",
                    tail="Jupiter",
                ),
            ],
        ),
    ),
    (
        "The band Queen was formed in London in 1970. Freddie Mercury was the "
        "lead vocalist, and Brian May played guitar.",
        Graph(
            entities=["Queen", "London", "Freddie Mercury", "Brian May"],
            relations=[
                Triplet(head="Queen", relation="was formed in", tail="London"),
                Triplet(
                    head="Freddie Mercury",
                    relation="was lead vocalist of",
                    tail="Queen",
                ),
                Triplet(
                    head="Brian May",
                    relation="played guitar for",
                    tail="Queen",
                ),
            ],
        ),
    ),
    (
        "The Sydney Opera House is a performing arts center located in Sydney, "
        "Australia. It was designed by Danish architect Jørn Utzon and opened "
        "in 1973.",
        Graph(
            entities=[
                "Sydney Opera House",
                "Sydney",
                "Australia",
                "Jørn Utzon",
            ],
            relations=[
                Triplet(
                    head="Sydney Opera House",
                    relation="is located in",
                    tail="Sydney",
                ),
                Triplet(
                    head="Sydney",
                    relation="is located in",
                    tail="Australia",
                ),
                Triplet(
                    head="Sydney Opera House",
                    relation="was designed by",
                    tail="Jørn Utzon",
                ),
            ],
        ),
    ),
]


def _wrap(text: str, as_list: bool) -> str | list[dict]:
    return [{"type": "text", "text": text}] if as_list else text


def _user_message_text(text: str) -> str:
    return f"Extract entities and relations from the following text:\n\n{text}"


def build_messages(
    text: str,
    content_as_list: bool,
    prompt_variant: PromptVariant = "minimal",
    assistant_response: str | None = None,
) -> list[dict]:
    system = (
        SYSTEM_PROMPT_MINIMAL if prompt_variant == "minimal" else SYSTEM_PROMPT_SCHEMA
    )
    messages: list[dict] = [
        {"role": "system", "content": _wrap(system, content_as_list)},
    ]

    if prompt_variant == "schema_examples":
        for ex_text, ex_graph in FEW_SHOT_EXAMPLES:
            messages.append(
                {
                    "role": "user",
                    "content": _wrap(_user_message_text(ex_text), content_as_list),
                }
            )
            messages.append(
                {
                    "role": "assistant",
                    "content": _wrap(ex_graph.to_response(), content_as_list),
                }
            )

    messages.append(
        {"role": "user", "content": _wrap(_user_message_text(text), content_as_list)}
    )

    if assistant_response is not None:
        messages.append(
            {"role": "assistant", "content": _wrap(assistant_response, content_as_list)}
        )
    return messages
