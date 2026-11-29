"""Step 6: split the Claude results by target item (known/new) and target type.

Reads the files the other scripts already wrote. No API call, no cost.

  python -I eval/analyze_claude.py
"""

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from metrics import K, bootstrap_ci  # noqa: E402
from run_claude import OUT_FILE, RESULTS, score  # noqa: E402


def load_table() -> pd.DataFrame:
    claude = pd.read_csv(OUT_FILE).drop_duplicates("user_id", keep="last")
    base = pd.read_csv(RESULTS / "baselines_ranks.csv")
    groups = base[base["system"] == "random"][["user_id", "target_item", "target_type"]]
    groups = groups[groups["user_id"].isin(claude["user_id"])]
    rows = [{"system": "claude", "user_id": u, **score(r)} for u, r in zip(claude["user_id"], claude["rank"])]
    emb_file = RESULTS / "embedding_ranks.csv"
    if emb_file.exists():  # written by embed_baseline.py
        emb = pd.read_csv(emb_file)
        rows += [{"system": s, "user_id": u, **score(r)} for s, u, r in zip(emb["system"], emb["user_id"], emb["rank"])
                 if u in set(claude["user_id"])]
    rows += [{"system": s, "user_id": u, **score(r)} for s, u, r in zip(base["system"], base["user_id"], base["rank"])
             if u in set(claude["user_id"])]
    return pd.DataFrame(rows).merge(groups, on="user_id")


def summarize(table: pd.DataFrame, by: list) -> pd.DataFrame:
    out = []
    for keys, g in table.groupby(by + ["system"]):
        low, high = bootstrap_ci(g["recall"])
        out.append(dict(zip(by + ["system"], keys if isinstance(keys, tuple) else (keys,)),
                        users=len(g), recall=g["recall"].mean(), ci_low=low, ci_high=high, ndcg=g["ndcg"].mean(), mrr=g["mrr"].mean()))
    return pd.DataFrame(out).round(3)


def main() -> None:
    table = load_table()
    print(f"ALL USERS  (Recall@{K})")
    print(summarize(table, []).to_string(index=False))
    for title, by in [("BY TARGET ITEM", ["target_item"]), ("BY TARGET TYPE", ["target_type"])]:
        print(f"\n{title}  (Recall@{K})")
        print(summarize(table, by).to_string(index=False))


if __name__ == "__main__":
    main()
