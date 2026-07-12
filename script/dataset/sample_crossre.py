"""Sample sentences from the CrossRE test set into evaluation-set candidates.

CrossRE (https://github.com/mainlp/CrossRE) covers six domains: ai,
literature, music, news, politics, science. Each sampled item follows the
testset item schema: provenance under "metadata", and an empty "answer"
graph to be authored separately.

Usage:
    python script/dataset/sample_crossre.py --per-domain 3 --seed 42
"""

import argparse
import json
import random
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path

DOMAINS = ["ai", "literature", "music", "news", "politics", "science"]

URL_TEMPLATE = (
    "https://raw.githubusercontent.com/mainlp/CrossRE/main/"
    "crossre_data/{domain}-test.json"
)

_DETOK_RULES = [
    (re.compile(r"\s+([.,!?;:%])"), r"\1"),
    (re.compile(r"\(\s+"), "("),
    (re.compile(r"\s+\)"), ")"),
    (re.compile(r"\[\s+"), "["),
    (re.compile(r"\s+\]"), "]"),
    (re.compile(r"\s+'\s*(s|t|re|ve|ll|m|d)\b"), r"'\1"),
    (re.compile(r"\s+n't\b"), "n't"),
    # CrossRE keeps plural suffixes of wiki-linked terms as a detached
    # token: "parameter s in" -> "parameters in".
    (re.compile(r"([a-z]) s\b"), r"\1s"),
]


@dataclass(frozen=True, slots=True)
class CrossRESentence:
    doc_key: str
    domain: str
    tokens: list[str]
    num_relations: int


def detokenize(tokens: list[str]) -> str:
    text = " ".join(tokens)
    for pattern, replacement in _DETOK_RULES:
        text = pattern.sub(replacement, text)
    return text


def parse_line(line: str, domain: str) -> CrossRESentence:
    raw = json.loads(line)
    return CrossRESentence(
        doc_key=raw["doc_key"],
        domain=domain,
        tokens=raw["sentence"],
        num_relations=len(raw["relations"]),
    )


def load_domain(domain: str) -> list[CrossRESentence]:
    url = URL_TEMPLATE.format(domain=domain)
    with urllib.request.urlopen(url) as response:
        body = response.read().decode("utf-8")
    return [parse_line(line, domain) for line in body.splitlines() if line.strip()]


def to_item(sentence: CrossRESentence) -> dict:
    return {
        "text": detokenize(sentence.tokens),
        "metadata": {
            "dataset": "CrossRE",
            "split": "test",
            "domain": sentence.domain,
            "doc_key": sentence.doc_key,
        },
        "answer": {
            "entities": [],
            "relations": [],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-domain", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--min-relations",
        type=int,
        default=1,
        help="Skip sentences with fewer annotated relations than this.",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/exp/crossre_samples.json")
    )
    args = parser.parse_args()

    rng = random.Random(args.seed)
    items: list[dict] = []
    for domain in DOMAINS:
        sentences = [
            s for s in load_domain(domain) if s.num_relations >= args.min_relations
        ]
        sampled = rng.sample(sentences, min(args.per_domain, len(sentences)))
        items.extend(to_item(s) for s in sampled)
        print(f"{domain}: sampled {len(sampled)} of {len(sentences)} eligible")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(items, ensure_ascii=False, indent=4))
    print(f"Wrote {len(items)} items to {args.output}")


if __name__ == "__main__":
    main()
