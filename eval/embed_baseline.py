"""Step 7: a baseline that reads titles like Claude does, but with no LLM.

Each item becomes a vector from its title. A user is the mean of the history vectors.
Candidates are ranked by cosine similarity to that user vector. It sees exactly what
Claude sees (titles only), so it separates "reads text" from "is smart".

  python -I eval/embed_baseline.py --limit 200
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_split import SEED  # noqa: E402
from run_claude import RESULTS, load_inputs, pick_users, short  # noqa: E402
from systems import target_rank  # noqa: E402

MODELS = {
    "emb_minilm": ("all-MiniLM-L6-v2", ""),
    "emb_e5": ("intfloat/multilingual-e5-base", "query: "),  # e5 needs a prefix
}
OUT_FILE = RESULTS / "embedding_ranks.csv"


def embed_titles(model_name: str, prefix: str, titles: list) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    texts = [prefix + short(t) for t in titles]
    return model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)


def user_scores(history_vecs: np.ndarray, candidate_vecs: np.ndarray) -> np.ndarray:
    """Cosine similarity between the mean history vector and each candidate."""
    user = history_vecs.mean(axis=0)
    norm = np.linalg.norm(user)
    if norm == 0:
        return np.zeros(len(candidate_vecs))
    return candidate_vecs @ (user / norm)  # candidate vectors are already unit length


def rank_users(users, history, cands, vec_of) -> list:
    past = history.groupby("user_id")["parent_asin"].agg(list).to_dict()
    rows = []
    for i, user in enumerate(users):
        lst = cands[cands["user_id"] == user].sort_values("position")
        scores = user_scores(np.stack([vec_of[a] for a in past[user]]),
                             np.stack([vec_of[a] for a in lst["parent_asin"]]))
        rng = np.random.default_rng([SEED, i, 99])
        rows.append({"user_id": user, "rank": target_rank(scores, lst["is_target"].to_numpy(), rng)})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=200)
    args = parser.parse_args()

    history, cands, titles = load_inputs()
    users = pick_users(cands["user_id"].unique().tolist(), args.limit)
    past = history[history["user_id"].isin(users)]
    mine = cands[cands["user_id"].isin(users)]
    needed = sorted(set(past["parent_asin"]) | set(mine["parent_asin"]))
    print(f"{len(users)} users, {len(needed):,} distinct titles to embed")

    frames = []
    for system, (model_name, prefix) in MODELS.items():
        vecs = embed_titles(model_name, prefix, [titles[a] for a in needed])
        out = pd.DataFrame(rank_users(users, past, mine, dict(zip(needed, vecs))))
        out["system"] = system
        frames.append(out)
        print(f"{system}: done")
    RESULTS.mkdir(exist_ok=True)
    pd.concat(frames).to_csv(OUT_FILE, index=False)
    print(f"saved {OUT_FILE}")


if __name__ == "__main__":
    main()
