"""Step 1: look at the Amazon Reviews 2023 files before building any split.

Reads eval/raw/<Category>.jsonl.gz and eval/raw/meta_<Category>.jsonl.gz
and prints columns, reviews per year, and how many users fit the split.
"""

import gzip
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parent / "raw"
CATEGORIES = ["All_Beauty", "Video_Games"]
CUTOFF = datetime(2022, 1, 1, tzinfo=timezone.utc)
MIN_BEFORE = 4


def read_jsonl(path: Path, keep: list[str]):
    """Yields (first_record_keys, rows) where rows only has the kept fields."""
    rows, keys = [], None
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            if keys is None:
                keys = list(record)
            rows.append({k: record.get(k) for k in keep})
    return keys, pd.DataFrame(rows)


def report(category: str) -> None:
    print(f"\n===== {category} =====")
    keys, reviews = read_jsonl(RAW / f"{category}.jsonl.gz", ["user_id", "parent_asin", "timestamp"])
    meta_keys, meta = read_jsonl(RAW / f"meta_{category}.jsonl.gz", ["parent_asin", "title"])

    print(f"review columns: {keys}")
    print(f"meta columns:   {meta_keys}")
    print(f"reviews: {len(reviews):,}  users: {reviews.user_id.nunique():,}  items: {reviews.parent_asin.nunique():,}")
    print(f"meta rows: {len(meta):,}")

    reviews["time"] = pd.to_datetime(reviews["timestamp"], unit="ms", utc=True)
    print("\nreviews per year:")
    print(reviews["time"].dt.year.value_counts().sort_index().to_string())

    titled = set(meta.loc[meta.title.fillna("").str.strip() != "", "parent_asin"])
    reviews["after"] = reviews["time"] >= CUTOFF
    reviews["has_title"] = reviews["parent_asin"].isin(titled)

    per_user = reviews.groupby("user_id").agg(
        before=("after", lambda s: int((~s).sum())),
        after=("after", "sum"),
        all_titled=("has_title", "all"),
    )
    fits = per_user[(per_user.before >= MIN_BEFORE) & (per_user.after >= 1)]
    print(f"\nusers with >= {MIN_BEFORE} reviews before {CUTOFF.date()} and >= 1 after: {len(fits):,}")
    print(f"  of them, every reviewed item has a title in meta: {int(fits.all_titled.sum()):,}")
    print(f"items in reviews with a title in meta: {reviews.drop_duplicates('parent_asin').has_title.mean():.1%}")


if __name__ == "__main__":
    for name in CATEGORIES:
        report(name)
    print("done", file=sys.stderr)
