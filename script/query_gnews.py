"""Sample gnews_articles descriptions from PostgreSQL into an evaluation set."""

import json
import os
from pathlib import Path

from sqlalchemy import create_engine, text

DATABASE_URL = os.environ.get(
    "DATABASE_URL"
)

OUTPUT_PATH = Path("data/evaluation_set_2.json")

QUERY = text(
    """
    select
        en_description
    from
        gnews_articles ga
    order by
        random()
    limit
        100
    """
)


def main() -> None:
    engine = create_engine(DATABASE_URL)
    with engine.connect() as conn:
        items = [
            {"text": row.en_description, "answer": {}}
            for row in conn.execute(QUERY)
        ]

    OUTPUT_PATH.write_text(json.dumps(items, ensure_ascii=False, indent=4))
    print(f"Wrote {len(items)} items to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
