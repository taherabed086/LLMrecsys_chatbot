# Offline evaluation: can an LLM beat simple baselines at next-item recommendation?

Status: final results on a 200-user sample (drawn from a fixed 2,000-user sample). The run was
stopped at 200 users by decision, see section 7.

## 1. Question

Given a user's purchase history and a short list of candidate items, can an LLM rank the
item the user actually chose next higher than simple non-AI systems can?
We measure Recall@5, nDCG@5 and MRR.

## 2. Setup

- **Data:** Amazon Reviews 2023, `Video_Games` (reviews plus item metadata).
- **Temporal split:** one global cutoff, 2022-01-01. History is a user's reviews before it.
  The target is the user's first review after it. Users need at least 4 history items,
  at least 1 item after the cutoff, and titles for all items. Duplicate user-item rows are
  removed (earliest kept). 18,291 users qualify.
- **Sample:** 2,000 users drawn at random (seed 42). The Claude run so far covers the first
  200 of a fixed random order of those users (the first 10 are inside the first 200).
- **Candidates:** 20 per user, the target plus 19 negatives, shuffled. Negatives are items
  reviewed before the cutoff whose popularity (number of pre-cutoff reviewers) is close to
  the target's, using log buckets 40% wider each step. They exclude the user's history, the
  target, and anything the user reviewed after the cutoff. Product type is not matched.
  The same list is given to every system.
- **Why matched popularity:** a first design (10 popular + 9 random negatives) made negatives
  about 84x more popular than targets (median 1,688 vs 20). Every popularity-biased system
  then lost by construction, including Item-kNN, which fell below random.

## 3. Systems

| System | What it sees | How it ranks |
|---|---|---|
| `random` | nothing | random scores (sanity check, expect about 25%) |
| `popularity` | pre-cutoff review counts | most reviewed first |
| `item_knn` | pre-cutoff user-item matrix | our own simple item-based CF: cosine similarity between item columns, score is the sum of similarities to history items. Unseen items score 0 |
| `emb_minilm`, `emb_e5` | item titles only | mean of history title vectors, cosine to each candidate. Models: `all-MiniLM-L6-v2` and `intfloat/multilingual-e5-base` |
| `claude` | history titles (oldest first) and the 20 candidate titles | `claude-sonnet-5-5`, effort medium, returns a ranking as structured JSON. A ranking that is not a full permutation of 1..20 counts as a miss (0 of 200 happened) |

Claude never sees popularity, product type, or which candidate is the target.

## 4. Results (200 users, Recall@5, 95% bootstrap interval)

| System | Recall@5 | 95% interval | nDCG@5 | MRR |
|---|---|---|---|---|
| `claude` | 0.640 | 0.580 to 0.710 | 0.469 | 0.450 |
| `emb_e5` | 0.465 | 0.395 to 0.530 | 0.346 | 0.357 |
| `emb_minilm` | 0.460 | 0.390 to 0.530 | 0.344 | 0.357 |
| `item_knn` | 0.310 | 0.250 to 0.375 | 0.211 | 0.240 |
| `popularity` | 0.195 | 0.135 to 0.250 | 0.115 | 0.146 |
| `random` | 0.195 | 0.140 to 0.250 | 0.126 | 0.176 |

Sanity check on all 2,000 users: `random` 0.243, `item_knn` 0.321, `popularity` 0.194.
The 200-user subset has a lower random and popularity score (0.195) than the full 2,000,
which shows how much a 200-user sample moves. Compare systems only inside the same users.

The 200 users are the final sample. The main comparison (all users) is the result of this
study. The splits below (known/new, type) are exploratory, because each group is small.

### By target item

| Target | Users | `claude` | `emb_minilm` | `emb_e5` | `item_knn` | `random` |
|---|---|---|---|---|---|---|
| Known before cutoff | 138 | 0.558 | 0.420 | 0.399 | 0.297 | 0.203 |
| New (no pre-cutoff reviews) | 62 | 0.823 | 0.548 | 0.613 | 0.339 | 0.177 |

`popularity` is 0.000 on new targets by construction. CF cannot rank unseen items, so the
known-target column is the fair comparison for `item_knn`.

### By target type

| Target type | Users | `claude` | `emb_minilm` | `emb_e5` | `item_knn` |
|---|---|---|---|---|---|
| Video Games | 97 | 0.680 | 0.443 | 0.474 | 0.309 |
| Other | 103 | 0.602 | 0.476 | 0.456 | 0.311 |

Intervals for the two types overlap for every system, so we do not claim a difference by type.

### Cost

- 0.0034 USD per user on average (about 1,430 input tokens, 50 output tokens).
- 0.67 USD for 200 users. About 6.4 USD would cover 2,000.

## 5. Reading the results

- Claude is clearly above Item-kNN (intervals do not overlap), also on known targets alone.
- A title-only embedding baseline with no LLM already beats Item-kNN. So a large part of
  Claude's advantage over Item-kNN comes from reading item text, not from LLM reasoning.
- Claude is above the embedding baselines by about 18 points overall (0.64 vs 0.46),
  with non-overlapping intervals. This is the gap we can attribute to Claude itself.
- The choice of embedding model did not matter here (0.460 vs 0.465).

## 6. Limitations

- **Possible memorization:** Claude may have seen Amazon data in training. Some of the
  18-point gap may be prior knowledge of these products. The design cannot separate this.
- **Sample size:** 200 users give intervals about 13 points wide. 2,000 users would give
  about 4. Group splits (known/new, type) are noisier still.
- **Sampled candidates:** a 20-item list is not a real catalog. The numbers compare systems
  against each other. They do not predict quality in a live store.
- **Residual popularity signal:** with matched buckets, Popularity scored 26.8% vs random
  24.1% on known targets in an earlier check, so targets are still slightly more popular
  than negatives inside a bucket (about 3 points).
- **Product type not matched:** some negatives are odd (for example a car phone holder).
  This helps systems that understand text more than Item-kNN.
- **Item-kNN is our own simple version**, not a library one. Stronger baselines (ALS, BPR,
  SASRec) were not tried, so we cannot say Claude beats the best CF.
- **Not exactly repeatable:** `claude-sonnet-5-5` does not allow setting `temperature`.
- **One category and one cutoff date** (`Video_Games`, 2022-01-01).

## 7. Decision and possible future work

The study stops at 200 users. Reason: Claude's interval (0.58 to 0.71) does not overlap
Item-kNN or the embedding baselines, so the main answer is clear. The cost is wide intervals
on subgroups and no claim against strong CF.

Not done, possible future work:

1. Run `claude` and the embedding baselines on all 2,000 users (about 6.4 USD).
2. Add a stronger CF baseline (`implicit` ALS or BPR), then SASRec if needed.
3. Sensitivity checks: other cutoff dates, requiring verified purchases, matching product type.
4. Add an Arabic evaluation on the `alnahal` catalog, where no user history exists yet.

## 8. How to reproduce

```bash
python -I eval/build_split.py
python -I eval/make_candidates.py
python -I eval/run_baselines.py
python -I eval/run_claude.py --limit 200 --max-cost 2.00
python -I eval/embed_baseline.py --limit 200
python -I eval/analyze_claude.py
```
