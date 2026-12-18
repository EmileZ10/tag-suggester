"""Cree un dataset a partir des dernieres questions Stack Overflow (API officielle, 300 requetes/jour sans cle).

    python fetch_stackexchange.py --count 500 --base data/stackoverflow_posts.csv --out data/stackoverflow_plus.csv
    cp configs/stackoverflow_posts.yaml configs/stackoverflow_plus.yaml     # la CI associe data/X.csv a configs/X.yaml

Le CSV obtenu (post_id, tag_name, tag_position, title) se reentraine avec train.py ou en le deposant dans data/ sur preprod.
Les questions Stack Overflow sont sous licence CC BY-SA 4.0 : citer la source en cas de republication.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

import stackexchange

COLUMNS = ["post_id", "tag_name", "tag_position", "title"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, default=300, help="nombre de questions (10 a 1000)")
    parser.add_argument("--base", type=Path, help="CSV existant a completer (les doublons sont retires)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        questions, _ = stackexchange.fetch_questions(args.count)
    except stackexchange.FetchError as e:
        print(f"Erreur : {e}", file=sys.stderr)
        return 2
    rows = pd.DataFrame(
        [{"post_id": q["post_id"], "tag_name": tag, "tag_position": i, "title": q["title"]} for q in questions for i, tag in enumerate(q["tags"])],
        columns=COLUMNS,
    )
    if args.base:
        rows = pd.concat([pd.read_csv(args.base)[COLUMNS], rows])
    rows = rows.drop_duplicates(["post_id", "tag_name"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.out, index=False)
    print(f"{len(questions)} questions recuperees, {rows.post_id.nunique()} au total dans {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
