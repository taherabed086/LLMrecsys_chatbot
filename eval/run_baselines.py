"""Step 4: run Random, Popularity and Item-kNN on the 200 sampled users.

Uses only interactions before the cutoff to build Item-kNN, so nothing from the
future leaks in. Prints the metric tables and saves every rank to eval/results/.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_split as B  # noqa: E402
from metrics import K, bootstrap_ci, mrr, ndcg_at_k, recall_at_k  # noqa: E402
from systems import ItemKNN, popularity_scores, random_scores, target_rank  # noqa: E402

DATA = HERE / "data"
RESULTS = HERE / "results"
MATRIX_FILE = DATA / "pre_cutoff_matrix.npz"
ITEMS_FILE = DATA / "pre_cutoff_items.csv"
SYSTEMS = ["random", "popularity", "item_knn"]


def build_matrix() -> tuple[sparse.csc_matrix, list]:
    df = B.dedupe(B.load_reviews())
    df = df[df["timestamp"] < B.CUTOFF_MS]
    users, _ = pd.factorize(df["user_id"])
    items, item_ids = pd.factorize(df["parent_asin"])
    shape = (int(users.max()) + 1, len(item_ids))
    return sparse.csc_matrix((np.ones(len(df)), (users, items)), shape=shape), list(item_ids)


def load_matrix() -> tuple[sparse.csc_matrix, list]:
    """The pre-cutoff matrix is slow to build, so it is saved after the first run."""
    if MATRIX_FILE.exists() and ITEMS_FILE.exists():
        return sparse.load_npz(MATRIX_FILE).tocsc(), pd.read_csv(ITEMS_FILE)["parent_asin"].tolist()
    matrix, items = build_matrix()
    sparse.save_npz(MATRIX_FILE, matrix)
    pd.Series(items, name="parent_asin").to_csv(ITEMS_FILE, index=False)
    return matrix, items


def rank_all(cands, history, pop, knn) -> pd.DataFrame:
    past = history.groupby("user_id")["parent_asin"].agg(list).to_dict()
    rows = []
    for i, (user, lst) in enumerate(cands.sort_values(["user_id", "position"]).groupby("user_id")):
        items = lst["parent_asin"].tolist()
        is_target = lst["is_target"].to_numpy()
        scores = {
            "random": random_scores(len(items), np.random.default_rng([B.SEED, i, 0])),
            "popularity": popularity_scores(items, pop),
            "item_knn": knn.scores(past[user], items),
        }
        for s, name in enumerate(SYSTEMS):
            rng = np.random.default_rng([B.SEED, i, s + 1])
            rows.append({"user_id": user, "system": name, "rank": target_rank(scores[name], is_target, rng)})
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, by: list) -> pd.DataFrame:
    out = []
    for keys, g in df.groupby(by + ["system"]):
        low, high = bootstrap_ci(g["recall"])
        out.append({**dict(zip(by + ["system"], keys if isinstance(keys, tuple) else (keys,))),
                    "users": len(g), f"Recall@{K}": g["recall"].mean(), "ci_low": low, "ci_high": high,
                    f"nDCG@{K}": g["ndcg"].mean(), "MRR": g["mrr"].mean()})
    return pd.DataFrame(out).round(3)


def main() -> None:
    cands = pd.read_csv(DATA / "candidates.csv")
    history = pd.read_csv(DATA / "history.csv")
    pop = pd.read_csv(DATA / "pop_before_cutoff.csv").set_index("parent_asin")["n_users"]
    info = pd.read_csv(DATA / "target_info.csv")[["user_id", "known_item", "main_category"]]

    matrix, items = load_matrix()
    print(f"pre-cutoff matrix: {matrix.shape[0]:,} users x {matrix.shape[1]:,} items, {matrix.nnz:,} interactions")
    knn = ItemKNN(matrix, items)

    df = rank_all(cands, history, pop, knn).merge(info, on="user_id")
    df["recall"] = df["rank"].map(recall_at_k)
    df["ndcg"] = df["rank"].map(ndcg_at_k)
    df["mrr"] = df["rank"].map(mrr)
    df["target_item"] = df["known_item"].map({True: "known", False: "new"})
    df["target_type"] = np.where(df["main_category"] == "Video Games", "Video Games", "other")

    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "baselines_ranks.csv", index=False)

    pd.set_option("display.width", 200)
    for title, by in [("ALL USERS", []), ("BY TARGET ITEM", ["target_item"]), ("BY TARGET TYPE", ["target_type"])]:
        print(f"\n== {title} ==")
        print(summarize(df, by).to_string(index=False))


if __name__ == "__main__":
    main()
