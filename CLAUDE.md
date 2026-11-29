# Smart Recommendation Assistant

## What this project is, in plain words

A chatbot that recommends real products. The user picks a catalog, writes what they want,
and Claude searches the catalog with tools, then answers with items that really exist.

The research question behind it (from the project brief):
can an LLM give relevant, personalized recommendations from a user's history and a set of
candidates, and does it beat a simple non-AI baseline on Recall@k and nDCG@k?

Built by Taher during an internship at Salla. The supervisor expects measurable results.

## Who you are working with

I am an intern and I am learning. I want to understand every change, not just get working code.

- Always reply in Arabic. Keep code, file names, commands and technical terms in English.
- Act as a senior engineer and mentor. For anything new: the idea first, then the code,
  then how I can check that it works.
- Be honest. If something is weak, wrong or not worth doing, say so. No flattery.
- Prefer small steps I can run and check over big rewrites.
- For long explanations, ask whether I want them written to `notes/` so I can read them
  in the Markdown preview.

## Decisions: always ask me first

A decision is any choice that changes behavior, results or structure. Examples: picking a model,
a library, a threshold or a constant, a data split, a file layout, adding a dependency,
deleting or rewriting code, or anything that changes search results.

Before any decision:

1. Stop and tell me there is a decision to make.
2. Explain the problem in one or two sentences.
3. Give 2 to 3 options. For each: what it does, the gain, the cost or risk.
4. Say which one you recommend and why.
5. Wait for my answer. Do not pick silently, even if one option looks obvious.

After a decision is made, add one line to the "Decision log" below with the reason.

Small mechanical things (fixing a typo, a missing import, a failing test caused by your own
last edit) do not need a decision. Just say what you fixed.

Before editing, creating or deleting any file, show the plan and wait for my OK.
After a change, tell me exactly how to verify it, and run the tests when code changed.

## Writing Arabic so it renders correctly

Arabic is right to left, and mixed English breaks the order. In every reply, including headings,
bullets, tables and the options of any question you ask me:

- Start every line, heading, bullet and option label with an Arabic word. Never start with
  English, a file name, a backtick or a number. Write "ملف `search.py`", not "`search.py` ملف".
- Wrap every English word, file name, function and command in backticks.
- Never end a sentence or a line with an English word. Add an Arabic word after it.
- Avoid parentheses around English terms. Use a comma or "يعني" instead.
- Put code and commands in their own code blocks.
- In tables, keep English terms in their own column when possible.

## Hard rules

- Never open, print or commit `.streamlit/secrets.toml`.
- Never commit anything under `data/raw/`.
- Never copy or reuse API keys seen in DevTools or anywhere else.
- Scraping: 1 second delay between requests, respect robots.txt, public product data only,
  no personal data.
- Never commit or push without my OK.

## How the system works

```
user message
  -> streamlit_app.py           (UI, chat history in st.session_state)
  -> recsys_chat/agent.py       (Claude tool-use loop, max 4 steps)
       -> search_catalog tool -> recsys_chat/search.py (embeddings + lexical boost)
       -> answer_user tool     (final message + item ids)
  -> _build_reply keeps only ids that appeared in search results
  -> recsys_chat/ui.py          (item cards)
```

The same search is also exposed to any MCP client through `mcp_server.py`.

## Files

| File | What it does |
|---|---|
| `streamlit_app.py` | The app: dataset choice, sample cards, chat loop |
| `recsys_chat/config.py` | Datasets, model names, thresholds, prompts, per-dataset rules |
| `recsys_chat/data.py` | Loads and validates `items_<dataset>.csv` (cached with `functools.cache`) |
| `recsys_chat/search.py` | Embeddings, cosine similarity, lexical boost, confidence level |
| `recsys_chat/agent.py` | Claude tool-use loop and the hallucination guard |
| `recsys_chat/ui.py` | Item cards and confidence badge |
| `mcp_server.py` | MCP server: `search_catalog`, `get_product`, `filter_by_price` |
| `scrape_store.py` | Collects the Al-Nahal Al-Jawal catalog from Mahally (sitemap + JSON-LD) |
| `build_items.py` | Adapters that turn each raw source into the shared table |
| `tests/test_logic.py` | Unit tests |
| `notebooks/` | `eda.ipynb`, `model_comparison.ipynb` |
| `eval/` | Planned: offline evaluation on Amazon Reviews 2023 |

## Data

- Shared table: `item_id, title, description, image_url, rating`. `alnahal` also has `price`, `category`.
- Datasets: Amazon Beauty, Amazon Video Games, Yelp (45,000 items each), `alnahal` (286 Arabic products).
- `alnahal`: price on all 286, rating on 193, category on only 5, 32 descriptions equal the title.
  Descriptions are mostly marketing text.
- `data/processed/embeddings_<dataset>.pt` is reused if it exists. Delete it after changing the
  items, the embedded text or the embedding model, or results will be silently wrong.
- `load_items` returns the same DataFrame on every call. Never modify it in place; copy first.

## Decision log

Why things are the way they are. Read this before proposing to change any of them.

- Claude never picks items from memory. It must call `search_catalog`, and `_build_reply` drops any
  id not seen in results. Reason: no invented products.
- `tool_choice` is "any", so Claude always answers through a tool. Reason: structured replies,
  text and cards never contradict each other.
- Each dataset has its own table and the user picks one. Reason: an earlier version mixed datasets
  and a Yelp business outranked real beauty products.
- Adapters in `build_items.py` map every source to one schema. Reason: the app does not care
  where data came from.
- Mahally data comes from the sitemap and JSON-LD, not from Algolia calls seen in DevTools.
  Reason: JSON-LD is a stable public standard; the Algolia calls were analytics, not a product API.
- `alnahal` uses `paraphrase-multilingual-MiniLM-L12-v2`. `intfloat/multilingual-e5-base` was tested:
  not clearly better on a few queries, about 1 GB, and its scores sit in a narrow 0.82 to 0.88 band,
  which breaks the current thresholds. Not adopted until the evaluation decides.
- Lexical boost (`LEXICAL_BONUS = 0.15` per shared word) was added because embeddings alone ignored
  exact product words. Kept until measured. Too large for models with narrow score ranges.
- Streamlit caching in `data.py` and `search.py` was replaced by `functools.cache`. Reason: the MCP
  server runs outside Streamlit.
- `mcp` is version 2.x, where `FastMCP` was renamed `MCPServer`. Pin `mcp>=2,<3`.
- Evaluation will use a global temporal split, not plain leave-one-out. Reason: plain
  leave-one-out leaks future data, for example popularity counted after the test date.
- Eval uses `Video_Games` only. Reason: `All_Beauty` has 415 usable users, `Video_Games` has 18,307.
- Eval cutoff is 2022-01-01. Users need at least 4 interactions before it and at least 1 after.
  Duplicate user-item rows are removed (earliest kept). `verified_purchase` is not required
  (it would cost 21% of users); it can be a sensitivity check later.
- Eval main non-AI baseline is Item-kNN (item-based CF) built on pre-cutoff data only. Popularity is
  kept as a sanity check, not as the main comparison. Reason: popularity is too weak to prove anything.
- Eval reports new items (unseen before the cutoff, 28% of targets, 5,080 of 18,291 users) separately from known items.
  Reason: CF cannot rank new items, so one blended number would be unfair.
- Eval uses a random sample of 2,000 eligible users with a fixed seed (it was 200 at first).
  Reason: with 200 users the 95% interval is about 6 points wide, so Item-kNN (29%) could not be
  told apart from random (25%). Popularity and CF are built from the full pre-cutoff data, not
  from the sample. Claude is first run on 10 users and the cost is reported before scaling up.
- Eval Claude run uses `claude-sonnet-5-5` with effort `medium`, no fallbacks (a fallback would
  switch the model mid-test; a refusal counts as a failed answer). Claude gets history titles
  (oldest first) and the 20 candidate titles, and returns a ranking as structured JSON; a ranking
  that is not a full permutation of 1..20 counts as a miss. It never sees popularity, product
  type, or which candidate is the target. `tool_choice` forcing is not used: Sonnet 5.5 rejects it.
  `temperature` cannot be set on this model, so runs are not exactly repeatable. Spend is capped
  by `--max-cost`, and finished users are skipped on rerun.
- Eval script reads the API key from the env var first, then from `.streamlit/secrets.toml` (`tomllib`).
  Reason: the key lives in one place, the same one the app uses. Claude Code never opens that file,
  so the user runs the real Claude calls in their own terminal.
- Claude run is staged: 10 users done (cost $0.0032 per user, 0 failed answers), then 200 with
  `--max-cost 2.00`, and 2,000 only after looking at the 200-user intervals. Reason: 10 users give
  intervals too wide to compare systems, and the cost of looking first is near zero (finished users are skipped).
- Eval adds a title-only embedding baseline (mean of history title vectors, cosine to candidates), run with
  both `all-MiniLM-L6-v2` and `intfloat/multilingual-e5-base` (prefix "query: "). Reason: it sees exactly what
  Claude sees, so it separates "reads text" from "is smart". On 200 users both models score about 46%,
  so the model choice did not matter here.
- Stronger baselines (ALS or BPR from `implicit`, then SASRec) are deferred until the 2,000-user
  results show whether they are needed. Item-kNN here is our own simple version (cosine, sums
  over all history items), not a library implementation.
- Eval candidates: target + 19 negatives, all known items (reviewed before the cutoff) with a
  popularity close to the target (log buckets, each 40% wider than the last, widened to neighbours when a bucket is too small).
  Doubling buckets left Popularity at 31.7% vs random 24.1% on known targets; base 1.4 gives 26.8%.
  Reason: the first design (10 popular + 9 random) put negatives about 84x more popular than
  targets (median 1,688 vs 20), so any popularity-biased system lost by construction (Item-kNN
  13% and Popularity 2.5% Recall@5, below random 22.5%). Negatives exclude the user's history, the
  target and everything the user reviewed after the cutoff. Product type is not matched; results
  are also reported by target type (Video Games vs other).
- Item-kNN uses cosine similarity between item columns of the pre-cutoff user-item matrix.
  Reason: standard, simple, and it corrects for item popularity. Score = sum of similarities
  between a candidate and the user's history items.

- Eval stops at 200 users (decided 2026-11-29): no 2,000 run and no ALS/BPR. Reason: Claude's interval
  (0.58 to 0.71) does not overlap Item-kNN or the embedding baselines, so the main answer is clear.
  Cost: wide intervals on subgroups and no claim against strong CF. Report: `notes/eval_report.md`.

- MCP `search_catalog` returns at most 20 items (`MAX_RESULTS`, decided 2026-11-29). Reason: one call must not dump the whole catalog.
- Arabic tokens: a leading ب, ل, و, ف, ك is stripped only when "ال" follows and the word is longer than 4 letters (decided 2026-11-29). Reason: "بالثوم" must match "ثوم" while "بركة", "ورد", "والد" stay intact. Known cost: "كالسيوم" or "كالوري" also lose the first letter. Only the lexical boost uses this, so embeddings need no rebuild.
- Claude API errors in `run_agent` are caught (`anthropic.APIError`), logged to stderr, and answered with a short friendly message and no cards (decided 2026-11-29). Reason: no traceback in front of the user. No extra retry: the SDK already retries twice.

## Known issues

- Confidence thresholds (0.55, 0.35) were tuned by eye on English data. The "high" badge is not
  reliable for Arabic.
- `search_catalog` in the agent says "Short English search phrase". For `alnahal` the query should
  be Arabic. Check before changing.
- No personalization in the app yet (no user history).

## Offline evaluation (done on 200 users, see Decision log and `notes/eval_report.md`)

Original plan, kept for reference:

Data: Amazon Reviews 2023 reviews file (user, item, rating, timestamp) for one category,
`All_Beauty` or `Video_Games`, chosen after checking how many usable users each has.

Setup:
- One global cutoff date. History = a user's interactions before it. Target = first interaction after it.
- Same 20 candidates for every system: the target, plus negatives (half popular before the cutoff,
  half random), shuffled per user.
- Systems: random (sanity check, Recall@5 should be near 25%), most popular (counted before the
  cutoff only), embeddings (mean of history vectors), Claude (ranks candidate ids, unknown ids rejected).
- Metrics: Recall@5, nDCG@5, MRR.
- Run Claude on 10 users first and report the cost before scaling up.
- Limitations to state in the report: sampled candidates, possible LLM memorization of Amazon data.

Work in a new `eval/` folder. Do not change existing files for this.

## Code style

- Comments and UI text in English, short and human-sounding. No em dashes.
- Small, single-purpose functions.
- No `print()` to stdout inside the MCP server, it breaks the stdio protocol. Use `sys.stderr`.

## Commands

```bash
python -m streamlit run streamlit_app.py
python -m pytest tests/ -v
python build_items.py
python scrape_store.py --limit 5
npx @modelcontextprotocol/inspector .venv/Scripts/python.exe mcp_server.py
```
