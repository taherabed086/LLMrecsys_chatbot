"""Step 3: build the 20 candidates for every sampled user.

Reads eval/data/ (from build_split.py) plus the raw files, and writes:
  candidates.csv        user_id, position, parent_asin, is_target, source
  candidate_items.csv   parent_asin, title, main_category for every candidate
  target_info.csv       user_id, parent_asin, main_category, known_item

The 19 wrong items are known items with a popularity close to the target's,
so a system cannot win (or lose) just by liking popular items.
Systems must rank candidates without looking at is_target or source.
"""

import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_split import CUTOFF_MS, SEED, load_reviews  # noqa: E402

DATA = HERE / "data"
RAW = HERE / "raw"

N_NEGATIVES = 19
BUCKET_BASE = 1.4  # each popularity bucket is about 40% wider than the one before it
MAX_BUCKET_GAP = 1  # the median negative may be at most this many buckets from the target


def bucket(n_users: float) -> int:
    """Popularity bucket on a log scale: every step multiplies the user count by BUCKET_BASE."""
    return int(math.log(n_users + 1, BUCKET_BASE))


def load_meta() -> pd.DataFrame:
    """parent_asin -> title and main_category, only for items with a title."""
    rows = []
    with gzip.open(RAW / "meta_Video_Games.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            title = (r.get("title") or "").strip()
            if title:
                rows.append((r["parent_asin"], title, r.get("main_category") or "None"))
    return pd.DataFrame(rows, columns=["parent_asin", "title", "main_category"]).set_index("parent_asin")


def future_items(users: list) -> dict:
    """Every item each sampled user reviewed after the cutoff."""
    reviews = load_reviews()
    after = reviews[reviews["user_id"].isin(users) & (reviews["timestamp"] >= CUTOFF_MS)]
    return after.groupby("user_id")["parent_asin"].agg(set).to_dict()


def build_buckets(pop: pd.Series, titled: set) -> dict:
    """bucket number -> sorted list of known items (reviewed before the cutoff, with a title)."""
    known = pop[pop.index.isin(titled)]
    buckets: dict = {}
    for item, n_users in known.items():
        buckets.setdefault(bucket(n_users), []).append(item)
    return {b: sorted(items) for b, items in buckets.items()}


def draw_matched(rng: np.random.Generator, buckets: dict, center: int, banned: set, n: int) -> list:
    """n items from the target's bucket; widen to neighbour buckets if there are too few."""
    for width in range(max(buckets) + 1):
        pool = [a for b in range(center - width, center + width + 1) for a in buckets.get(b, []) if a not in banned]
        if len(pool) >= n:
            return list(rng.choice(pool, size=n, replace=False))
    raise ValueError("not enough known items to draw negatives")


def candidates_for(user, i, target, target_pop, banned, buckets) -> list[dict]:
    rng = np.random.default_rng([SEED, i])
    negatives = draw_matched(rng, buckets, bucket(target_pop), banned | {target}, N_NEGATIVES)
    items = [(target, "target")] + [(a, "matched") for a in negatives]
    order = rng.permutation(len(items))
    return [
        {"user_id": user, "position": pos + 1, "parent_asin": items[k][0],
         "is_target": items[k][1] == "target", "source": items[k][1]}
        for pos, k in enumerate(order)
    ]


def build(history, targets, future, pop, titled) -> pd.DataFrame:
    buckets = build_buckets(pop, titled)
    past = history.groupby("user_id")["parent_asin"].agg(set).to_dict()
    target_of = dict(zip(targets["user_id"], targets["parent_asin"]))
    rows = []
    for i, user in enumerate(sorted(target_of)):
        target = target_of[user]
        banned = past[user] | future.get(user, set())
        rows += candidates_for(user, i, target, pop.get(target, 0), banned, buckets)
    return pd.DataFrame(rows)


def bucket_gaps(cands: pd.DataFrame, pop: pd.Series) -> pd.Series:
    """For every wrong item: how many buckets away it is from its list's target."""
    shown = cands.assign(b=[bucket(pop.get(a, 0)) for a in cands["parent_asin"]])
    target_bucket = shown[shown["is_target"]].set_index("user_id")["b"]
    wrong = shown[~shown["is_target"]]
    return (wrong["b"] - wrong["user_id"].map(target_bucket)).abs()


def check(cands, history, future, titled, pop) -> None:
    per_user = cands.groupby("user_id")
    assert per_user.size().eq(20).all(), "a list does not have 20 items"
    assert per_user["is_target"].sum().eq(1).all(), "a list needs exactly one target"
    assert not cands.duplicated(["user_id", "parent_asin"]).any(), "duplicate candidate"
    assert cands["parent_asin"].isin(titled).all(), "candidate without a title"
    past = set(zip(history["user_id"], history["parent_asin"]))
    wrong = cands[~cands["is_target"]]
    assert not any(k in past for k in zip(wrong["user_id"], wrong["parent_asin"])), "negative in history"
    assert not any(a in future.get(u, set()) for u, a in zip(wrong["user_id"], wrong["parent_asin"])), "negative reviewed after cutoff"
    assert bucket_gaps(cands, pop).median() <= MAX_BUCKET_GAP, "negatives are not close in popularity"


def main() -> None:
    history = pd.read_csv(DATA / "history.csv")
    targets = pd.read_csv(DATA / "targets.csv")
    pop = pd.read_csv(DATA / "pop_before_cutoff.csv").set_index("parent_asin")["n_users"]
    meta = load_meta()
    titled = set(meta.index)
    future = future_items(sorted(targets["user_id"]))

    cands = build(history, targets, future, pop, titled)
    check(cands, history, future, titled, pop)
    assert cands.equals(build(history, targets, future, pop, titled)), "not deterministic"

    cands.to_csv(DATA / "candidates.csv", index=False)
    meta.loc[sorted(set(cands["parent_asin"]))].to_csv(DATA / "candidate_items.csv")
    info = targets[["user_id", "parent_asin", "known_item"]].join(
        meta["main_category"], on="parent_asin"
    )
    info.to_csv(DATA / "target_info.csv", index=False)

    shown = cands.assign(pop=pop.reindex(cands["parent_asin"]).fillna(0).to_numpy())
    print(f"users: {cands.user_id.nunique()}, candidates: {len(cands)}")
    print(f"distinct candidate items: {cands.parent_asin.nunique():,}")
    print("median popularity by source:", shown.groupby("source")["pop"].median().to_dict())
    print("bucket gap between negatives and target:", bucket_gaps(cands, pop).describe()[["mean", "50%", "max"]].round(2).to_dict())
    print("all checks passed")


if __name__ == "__main__":
    main()
