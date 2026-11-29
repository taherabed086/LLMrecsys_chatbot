"""Step 5: let Claude rank the 20 candidates of each sampled user.

Claude sees the user's history titles (oldest first) and the 20 candidate titles.
It does not see popularity, product type, which candidate is the target, or
where a candidate came from. Results are appended to eval/results/claude_ranks.csv
one user at a time, so a rerun skips users that are already paid for.

  python -I eval/run_claude.py --dry-run          # print one prompt, no API call
  python -I eval/run_claude.py --limit 10         # real run on 10 users
"""

import argparse
import csv
import json
import os
import sys
import tomllib
from pathlib import Path

import anthropic
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_split import SEED  # noqa: E402
from metrics import K, bootstrap_ci, mrr, ndcg_at_k, recall_at_k  # noqa: E402

DATA = HERE / "data"
RESULTS = HERE / "results"
OUT_FILE = RESULTS / "claude_ranks.csv"
SECRETS = HERE.parent / ".streamlit" / "secrets.toml"

MODEL = "claude-sonnet-5-5"
EFFORT = "medium"
PRICE_IN, PRICE_OUT = 2.00, 10.00  # USD per million tokens
MAX_TITLE = 120
N_CANDIDATES = 20
MAX_COST_DEFAULT = 1.00

SYSTEM = (
    "You help evaluate a product recommender. A shopper in an online video-game store "
    "has reviewed the items listed under History, oldest first. Rank the numbered "
    "candidates from the one this shopper is most likely to buy next to the least likely. "
    "Use only the information given. Return every candidate number exactly once."
)
SCHEMA = {
    "type": "object",
    "properties": {"ranking": {"type": "array", "items": {"type": "integer"}}},
    "required": ["ranking"],
    "additionalProperties": False,
}
FIELDS = ["user_id", "rank", "ranking", "status", "stop_reason", "input_tokens", "output_tokens", "cost_usd"]


def load_api_key(secrets_path: Path = SECRETS) -> str | None:
    """Env var first, then the app's secrets.toml. Never prints the key."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if key:
        return key
    if secrets_path.exists():
        with open(secrets_path, "rb") as f:
            return tomllib.load(f).get("ANTHROPIC_API_KEY")
    return None


def short(title: str) -> str:
    return title if len(title) <= MAX_TITLE else title[: MAX_TITLE - 3] + "..."


def build_prompt(history_titles: list, candidate_titles: list) -> str:
    history = "\n".join(f"- {short(t)}" for t in history_titles)
    candidates = "\n".join(f"{i}. {short(t)}" for i, t in enumerate(candidate_titles, start=1))
    return f"History (oldest first):\n{history}\n\nCandidates:\n{candidates}"


def valid_ranking(ranking, n: int = N_CANDIDATES) -> bool:
    ok_types = isinstance(ranking, list) and all(isinstance(x, int) and not isinstance(x, bool) for x in ranking)
    return ok_types and sorted(ranking) == list(range(1, n + 1))


def parse_ranking(response, n: int = N_CANDIDATES) -> tuple:
    """(ranking or None, status). Checks stop_reason before reading the content."""
    if response.stop_reason != "end_turn":
        return None, response.stop_reason
    text = next((b.text for b in response.content if b.type == "text"), "")
    try:
        ranking = json.loads(text)["ranking"]
    except (ValueError, KeyError, TypeError):
        return None, "bad_json"
    return (ranking, "ok") if valid_ranking(ranking, n) else (None, "bad_ranking")


def target_rank(ranking: list, target_position: int) -> int:
    """1-based place of the target. The ranking lists candidate numbers, best first."""
    return ranking.index(target_position) + 1


def cost_usd(input_tokens: int, output_tokens: int) -> float:
    return input_tokens * PRICE_IN / 1e6 + output_tokens * PRICE_OUT / 1e6


def load_inputs() -> tuple:
    history = pd.read_csv(DATA / "history.csv").sort_values(["user_id", "timestamp"])
    cands = pd.read_csv(DATA / "candidates.csv").sort_values(["user_id", "position"])
    titles = pd.concat([pd.read_csv(DATA / "items.csv"), pd.read_csv(DATA / "candidate_items.csv")])
    titles = titles.drop_duplicates("parent_asin").set_index("parent_asin")["title"]
    return history, cands, titles


def pick_users(users: list, limit: int) -> list:
    """Fixed random order, so the first 10 are also inside the first 200."""
    order = np.random.default_rng(SEED).permutation(sorted(users))
    return list(order[:limit])


def ask(client: anthropic.Anthropic, prompt: str):
    return client.messages.create(
        model=MODEL,
        max_tokens=16000,
        system=SYSTEM,
        messages=[{"role": "user", "content": prompt}],
        output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": SCHEMA}},
    )


def rank_one(client, user, history, cands, titles) -> dict:
    past = [titles[a] for a in history[history["user_id"] == user]["parent_asin"]]
    mine = cands[cands["user_id"] == user]
    prompt = build_prompt(past, [titles[a] for a in mine["parent_asin"]])
    row = {"user_id": user, "rank": "", "ranking": "", "status": "", "stop_reason": "",
           "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
    try:
        response = ask(client, prompt)
    except anthropic.APIError as e:
        row["status"] = f"api_error:{type(e).__name__}"
        return row
    ranking, status = parse_ranking(response)
    row.update(status=status, stop_reason=response.stop_reason,
               input_tokens=response.usage.input_tokens, output_tokens=response.usage.output_tokens)
    row["cost_usd"] = round(cost_usd(row["input_tokens"], row["output_tokens"]), 6)
    if ranking:
        target_position = int(mine[mine["is_target"]]["position"].iloc[0])
        row.update(rank=target_rank(ranking, target_position), ranking=json.dumps(ranking))
    return row


def done_users() -> set:
    """Users the API already answered. Key or connection failures are retried on rerun."""
    if not OUT_FILE.exists():
        return set()
    old = pd.read_csv(OUT_FILE)
    return set(old.loc[~old["status"].str.startswith("api_error"), "user_id"])


def append(row: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    new = not OUT_FILE.exists()
    with open(OUT_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(row)


def score(rank) -> dict:
    """A failed answer counts as a miss on every metric."""
    if pd.isna(rank):
        return {"recall": 0.0, "ndcg": 0.0, "mrr": 0.0}
    rank = int(rank)
    return {"recall": recall_at_k(rank), "ndcg": ndcg_at_k(rank), "mrr": mrr(rank)}


def summarize(users: list) -> None:
    claude = pd.read_csv(OUT_FILE).drop_duplicates("user_id", keep="last")  # a retry replaces its failed row
    claude = claude[claude["user_id"].isin(users)]
    rows = [{"system": "claude", **score(r), "user_id": u} for u, r in zip(claude["user_id"], claude["rank"])]
    base = pd.read_csv(RESULTS / "baselines_ranks.csv")
    base = base[base["user_id"].isin(set(claude["user_id"]))]
    rows += [{"system": s, **score(r), "user_id": u} for s, r, u in zip(base["system"], base["rank"], base["user_id"])]
    table = pd.DataFrame(rows)
    out = []
    for system, g in table.groupby("system"):
        low, high = bootstrap_ci(g["recall"])
        out.append({"system": system, "users": len(g), f"Recall@{K}": g["recall"].mean(), "ci_low": low,
                    "ci_high": high, f"nDCG@{K}": g["ndcg"].mean(), "MRR": g["mrr"].mean()})
    print(pd.DataFrame(out).round(3).to_string(index=False))
    failed = claude[claude["status"] != "ok"]
    print(f"\nclaude failed answers: {len(failed)} of {len(claude)}", failed["status"].value_counts().to_dict())
    print(f"claude cost so far: ${claude['cost_usd'].sum():.4f}, per user: ${claude['cost_usd'].mean():.4f}")
    print(f"tokens per user: input {claude['input_tokens'].mean():.0f}, output {claude['output_tokens'].mean():.0f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-cost", type=float, default=MAX_COST_DEFAULT, help="stop when this many USD were spent")
    args = parser.parse_args()

    history, cands, titles = load_inputs()
    users = pick_users(cands["user_id"].unique().tolist(), args.limit)

    if args.dry_run:
        user = users[0]
        past = [titles[a] for a in history[history["user_id"] == user]["parent_asin"]]
        mine = cands[cands["user_id"] == user]
        print("SYSTEM:\n" + SYSTEM + "\n\nUSER:\n" + build_prompt(past, [titles[a] for a in mine["parent_asin"]]))
        return

    api_key = load_api_key()
    if not api_key:
        sys.exit("no ANTHROPIC_API_KEY in the environment or in .streamlit/secrets.toml")
    client = anthropic.Anthropic(api_key=api_key)
    todo = [u for u in users if u not in done_users()]
    print(f"model {MODEL}, effort {EFFORT}: {len(users)} users selected, {len(todo)} still to run")
    spent = 0.0
    for user in todo:
        if spent >= args.max_cost:
            print(f"stopped: spent ${spent:.4f}, the --max-cost limit is ${args.max_cost}")
            break
        row = rank_one(client, user, history, cands, titles)
        append(row)
        spent += row["cost_usd"]
        print(f"user {user[:8]}: {row['status']}, rank {row['rank']}, ${row['cost_usd']:.4f}")
    summarize(users)


if __name__ == "__main__":
    main()
