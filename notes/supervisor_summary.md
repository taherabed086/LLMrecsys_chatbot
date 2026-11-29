# Smart Recommendation Assistant: summary of results

## Question

Can an LLM give relevant recommendations from a user's history and a set of candidates,
and does it beat simple non-AI baselines on Recall@5 and nDCG@5?

## What was built

- A chatbot that recommends real products. Claude searches the catalog with a tool and can
  only show items that appeared in the search results, so it cannot invent products.
- Catalogs: Amazon Beauty, Amazon Video Games, Yelp, and an Arabic store (286 products).
- The same search is available to any MCP client through a small MCP server.

## How it was tested

- Data: Amazon Reviews 2023, Video Games. One global cutoff date (2022-01-01): history is
  what a user reviewed before it, the target is the first item reviewed after it.
- Each user gets 20 candidates: the target plus 19 negatives of similar popularity.
  Every system ranks the same list.
- 200 users, fixed random seed. Intervals are 95% bootstrap.

## Results (Recall@5)

| System | Recall@5 | 95% interval | nDCG@5 |
|---|---|---|---|
| Claude (`claude-sonnet-5-5`) | 0.640 | 0.58 to 0.71 | 0.469 |
| Title embeddings (two models) | 0.46 | 0.39 to 0.53 | 0.34 |
| Item-kNN (collaborative filtering) | 0.310 | 0.25 to 0.38 | 0.211 |
| Most popular | 0.195 | 0.14 to 0.25 | 0.115 |
| Random | 0.195 | 0.14 to 0.25 | 0.126 |

Cost: about 0.0034 USD per user, 0.67 USD for the 200 users.

## What this shows

- Claude beats Item-kNN by about 33 points, and the intervals do not overlap.
- A plain embedding baseline on titles already beats Item-kNN. So a large part of the gain
  comes from reading item text, not from LLM reasoning. Claude still adds about 18 points
  over the embeddings.

## Main limitations

- Claude may have seen Amazon data in training, so some of the gain may be memorization.
- Candidate lists are sampled (20 items), so the numbers compare systems with each other.
  They do not predict quality in a live store.
- Item-kNN is our own simple version. We did not test ALS, BPR or SASRec, so we cannot say
  Claude beats the best collaborative filtering.
- 200 users: group splits (known vs new items, product type) are exploratory only.

## Not done, and why

- Run on 2,000 users (about 6.4 USD) and stronger baselines: the main answer was already
  clear, so we stopped. Both are listed as future work.
- Arabic evaluation: the Arabic store has no user history, so Recall cannot be measured.

Full details: `notes/eval_report.md`.
