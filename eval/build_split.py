"""Step 2: temporal split and a small development sample for Video_Games.

Reads eval/raw/ and writes eval/data/:
  history.csv                user_id, parent_asin, timestamp (before the cutoff)
  targets.csv                first interaction after the cutoff, plus known_item
  pop_before_cutoff.csv      users per item before the cutoff, from the FULL data
  items.csv                  titles for the items used by the sample
"""

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
OUT = HERE / "data"

CUTOFF_MS = int(pd.Timestamp("2022-01-01", tz="UTC").timestamp() * 1000)
MIN_BEFORE = 4
SAMPLE_USERS = 2000
SEED = 42


def load_reviews() -> pd.DataFrame:
    rows = []
    with gzip.open(RAW / "Video_Games.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            rows.append((r["user_id"], r["parent_asin"], r["timestamp"]))
    return pd.DataFrame(rows, columns=["user_id", "parent_asin", "timestamp"])


def load_titles() -> pd.Series:
    """parent_asin -> title, only for items that have a non-empty title."""
    rows = []
    with gzip.open(RAW / "meta_Video_Games.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            title = (r.get("title") or "").strip()
            if title:
                rows.append((r["parent_asin"], title))
    return pd.Series(dict(rows), name="title")


def dedupe(df: pd.DataFrame) -> pd.DataFrame:
    """One row per user and item; the earliest interaction wins."""
    return df.sort_values("timestamp", kind="stable").drop_duplicates(["user_id", "parent_asin"])


def eligible_users(df: pd.DataFrame, titled: set) -> pd.Index:
    flags = pd.DataFrame(
        {
            "user_id": df["user_id"],
            "after": df["timestamp"] >= CUTOFF_MS,
            "titled": df["parent_asin"].isin(titled),
        }
    )
    per_user = flags.groupby("user_id").agg(
        total=("after", "size"), after=("after", "sum"), all_titled=("titled", "all")
    )
    before = per_user["total"] - per_user["after"]
    ok = (before >= MIN_BEFORE) & (per_user["after"] >= 1) & per_user["all_titled"]
    return per_user.index[ok]


def pick_sample(users: pd.Index) -> list:
    rng = np.random.default_rng(SEED)
    return sorted(rng.choice(sorted(users), size=SAMPLE_USERS, replace=False))


def check(history: pd.DataFrame, targets: pd.DataFrame, users: list) -> None:
    assert history["timestamp"].lt(CUTOFF_MS).all(), "history has a row after the cutoff"
    assert targets["timestamp"].ge(CUTOFF_MS).all(), "target is before the cutoff"
    assert not history.duplicated(["user_id", "parent_asin"]).any(), "duplicate in history"
    assert targets["user_id"].is_unique and len(targets) == len(users) == SAMPLE_USERS
    assert history.groupby("user_id").size().ge(MIN_BEFORE).all(), "history too short"
    seen = set(zip(history["user_id"], history["parent_asin"]))
    assert not any(k in seen for k in zip(targets["user_id"], targets["parent_asin"])), "target in history"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    reviews = load_reviews()
    titles = load_titles()
    df = dedupe(reviews)
    print(f"reviews {len(reviews):,} -> after dedupe {len(df):,}")

    users = eligible_users(df, set(titles.index))
    print(f"eligible users (>= {MIN_BEFORE} before, >= 1 after, all items titled): {len(users):,}")
    sample = pick_sample(users)

    before = df[df["timestamp"] < CUTOFF_MS]
    popularity = before["parent_asin"].value_counts().rename("n_users")

    mine = df[df["user_id"].isin(sample)]
    history = mine[mine["timestamp"] < CUTOFF_MS]
    targets = mine[mine["timestamp"] >= CUTOFF_MS].drop_duplicates("user_id", keep="first").copy()
    targets["known_item"] = targets["parent_asin"].isin(popularity.index)
    check(history, targets, sample)

    used = set(history["parent_asin"]) | set(targets["parent_asin"])
    history.to_csv(OUT / "history.csv", index=False)
    targets.to_csv(OUT / "targets.csv", index=False)
    popularity.rename_axis("parent_asin").to_csv(OUT / "pop_before_cutoff.csv")
    titles[titles.index.isin(used)].rename_axis("parent_asin").to_csv(OUT / "items.csv")

    print(f"sample users: {len(sample)}, history rows: {len(history):,}")
    print(f"targets already known before the cutoff: {targets.known_item.mean():.1%}")
    print(f"items with a title saved: {len(used):,}")
    print("all checks passed")


if __name__ == "__main__":
    main()
