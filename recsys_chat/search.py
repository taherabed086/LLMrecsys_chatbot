"""Semantic search inside a single, user-selected dataset."""

import re
from functools import cache

import pandas as pd
import torch
from sentence_transformers import SentenceTransformer, util

from recsys_chat.config import (
    CONFIDENCE_THRESHOLDS,
    DEFAULT_EMBEDDING_MODEL,
    EMBEDDING_MODELS,
    LEXICAL_BONUS,
    PROCESSED_DIR,
    TOP_K_MATCHES,
)

_TOKEN_RE = re.compile(r"\w+")


def _normalize_token(token: str) -> str:
    """Collapses common Arabic spelling variants so lexical overlap isn't
    missed over the definite article or alef/taa-marbuta variants
    (e.g. "العسل" vs "عسل", "حبة" vs "حبه")."""
    token = re.sub(r"[إأآ]", "ا", token)
    token = token.replace("ى", "ي").replace("ة", "ه")
    # A one-letter prefix (ب ل و ف ك) is dropped only when "ال" follows it, so
    # "بالثوم" becomes "ثوم" but "بركة" and "ورد" stay intact.
    if len(token) > 4 and token[0] in "بلوفك" and token[1:3] == "ال":
        token = token[1:]
    if token.startswith("ال") and len(token) > 3:
        token = token[2:]
    return token


def _tokens(text: str) -> set:
    return {_normalize_token(t) for t in _TOKEN_RE.findall(text.lower())}


def embedding_model_name(dataset: str) -> str:
    return EMBEDDING_MODELS.get(dataset, DEFAULT_EMBEDDING_MODEL)


@cache
def load_embedding_model(model_name: str) -> SentenceTransformer:
    """Small local model; no API cost per query."""
    return SentenceTransformer(model_name)


@cache
def get_embeddings(dataset: str, titles: tuple) -> torch.Tensor:
    """One embedding per item title, saved to disk after the first run."""
    path = PROCESSED_DIR / f"embeddings_{dataset}.pt"
    if path.exists():
        return torch.load(path)

    model = load_embedding_model(embedding_model_name(dataset))
    vectors = model.encode(
        list(titles), convert_to_tensor=True, batch_size=32, show_progress_bar=True
    )
    torch.save(vectors, path)
    return vectors


def confidence_level(score: float) -> str:
    if score >= CONFIDENCE_THRESHOLDS["high"]:
        return "high"
    if score >= CONFIDENCE_THRESHOLDS["medium"]:
        return "medium"
    if score > CONFIDENCE_THRESHOLDS["low"]:
        return "low"
    return "none"


def search(
    query: str, items: pd.DataFrame, dataset: str, extra_text: str = ""
) -> tuple[pd.DataFrame, str]:
    """Returns the closest items (with a 'score' column) and a confidence level.

    extra_text: the user's own message, in whatever language they wrote it.
    The search tool asks Claude for an English query, so for non-English
    catalogs the literal words the user actually typed would otherwise never
    reach the lexical bonus below. Passing them in separately does not
    depend on Claude translating (or not translating) anything.
    """
    vectors = get_embeddings(dataset, tuple(items["title"]))
    model = load_embedding_model(embedding_model_name(dataset))
    query_vector = model.encode(query, convert_to_tensor=True)

    semantic_scores = util.cos_sim(query_vector, vectors)[0]

    # Rank with a small per-word lexical bonus on top of the semantic score
    # (see LEXICAL_BONUS), but keep reporting the semantic-only score as
    # the confidence, so a literal word match affects ranking, not the
    # similarity number shown to the user.
    query_tokens = _tokens(query) | _tokens(extra_text)
    overlap = torch.tensor(
        [len(query_tokens & _tokens(title)) for title in items["title"]],
        dtype=semantic_scores.dtype,
    )
    ranking_scores = semantic_scores + LEXICAL_BONUS * overlap

    top = ranking_scores.topk(min(TOP_K_MATCHES, len(ranking_scores)))

    results = items.iloc[top.indices.tolist()].copy()
    results["score"] = [round(semantic_scores[i].item(), 3) for i in top.indices.tolist()]
    return results, confidence_level(results["score"].iloc[0])
