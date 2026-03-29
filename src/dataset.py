from typing import List

import torch
from torch.utils.data import Dataset, DataLoader
from src.type import Triplet, Graph


def parse_rebel_triplets(triplet_string: str) -> List[Triplet]:
    """Parse REBEL's linearized format into structured dicts."""
    triplets = []
    head, tail, relation = "", "", ""
    current = "x"

    for token in triplet_string.strip().split():
        if token == "<triplet>":
            if relation != "":
                triplets.append(Triplet(
                    head=head.strip(),
                    relation=relation.strip(),
                    tail=tail.strip(),
                ))
            current, head, relation, tail = "t", "", "", ""
        elif token == "<subj>":
            if relation != "":
                triplets.append(Triplet(
                    head=head.strip(),
                    relation=relation.strip(),
                    tail=tail.strip(),
                ))
            current, tail = "s", ""
        elif token == "<obj>":
            current, relation = "o", ""
        else:
            if current == "t":
                head += " " + token
            elif current == "s":
                tail += " " + token
            elif current == "o":
                relation += " " + token

    if head and relation and tail:
        triplets.append(Triplet(
            head=head.strip(),
            relation=relation.strip(),
            tail=tail.strip(),
        ))
    return triplets



class TripletExtractionDataset(Dataset):
    """
    PyTorch Dataset for the triplet extraction task.

    Each item is a tokenized chat conversation:
        System: "You are a knowledge graph extraction assistant..."
        User:   "Extract entities and relations from: <text>"
        Assistant: <JSON output>

    KEY CONCEPT - Label masking:
        We only want the model to learn from the assistant's response,
        not from the system prompt or user message. So we set labels
        to -100 (ignored by CrossEntropyLoss) for everything except
        the assistant's tokens.

        Full sequence:  [system tokens] [user tokens] [assistant tokens]
        Labels:         [-100, -100, ...] [-100, -100, ...] [real labels]
    """

    def __init__(self, raw_dataset, tokenizer, max_seq_length: int = 1024, num_samples: int = 5000):
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.examples = []

        raw_dataset = raw_dataset.shuffle(seed=42).select(
            range(min(num_samples, len(raw_dataset)))
        )

        system_prompt = (
            "You are a knowledge graph extraction assistant. "
            "Given a text, extract all entities and their relations as JSON. "
            "Output only valid JSON with no additional text."
        )

        skipped = 0
        for item in raw_dataset:
            triplets = parse_rebel_triplets(item["triplets"])
            if not triplets:
                skipped += 1
                continue

            entities = sorted(set(
                [t["head"] for t in triplets] + [t["tail"] for t in triplets]
            ))
            output = json.dumps(
                {"entities": entities, "relations": triplets},
                ensure_ascii=False,
            )

            # Build messages WITHOUT assistant response
            # to find where "prompt" ends and "completion" begins
            prompt_messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Extract entities and relations from the following text:\n\n{item['context']}"},
            ]
            full_messages = prompt_messages + [
                {"role": "assistant", "content": output},
            ]

            # Tokenize prompt-only (to find where assistant starts)
            prompt_text = tokenizer.apply_chat_template(
                prompt_messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)

            # Tokenize full conversation
            full_text = tokenizer.apply_chat_template(
                full_messages,
                tokenize=False,
                add_generation_prompt=False,
            )
            full_ids = tokenizer.encode(full_text, add_special_tokens=False)

            if len(full_ids) > max_seq_length:
                skipped += 1
                continue

            self.examples.append({
                "input_ids": full_ids,
                "prompt_length": len(prompt_ids),
            })

        print(f"Dataset: {len(self.examples)} examples, skipped {skipped}")

    def _parse_rebel_triplets(self, context, triplets_string: str) -> List[Triplet] | None:
        """
        Parse REBEL's linearized format into structured dicts.

        Args:
            context: source text. triplets are extracted from this text.
            triplets_string: triplets in REBEL's linearized format.
        """
        triplets = parse_rebel_triplets(triplet_string)

        if not triplets:
            return None

        entities = sorted(set(
            [t["head"] for t in triplets] + [t["tail"] for t in triplets]
        ))
        output = json.dumps(
            {"entities": entities, "relations": triplets},
            ensure_ascii=False,
        )

        # Build messages WITHOUT assistant response
        # to find where "prompt" ends and "completion" begins
        prompt_messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Extract entities and relations from the following text:\n\n{item['context']}"},
        ]
        full_messages = prompt_messages + [
            {"role": "assistant", "content": output},
        ]

        # Tokenize prompt-only (to find where assistant starts)
        prompt_text = tokenizer.apply_chat_template(
            prompt_messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)

        # Tokenize full conversation
        full_text = tokenizer.apply_chat_template(
            full_messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        full_ids = tokenizer.encode(full_text, add_special_tokens=False)

        if len(full_ids) > max_seq_length:
            skipped += 1
            continue

        self.examples.append({
            "input_ids": full_ids,
            "prompt_length": len(prompt_ids),
        })

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


if __name__ == "__main__":
    txt = "<triplet> Philippine one hundred-peso note <subj> 100 <obj> face value"
    triplets = parse_rebel_triplets(txt)
    print(triplets)