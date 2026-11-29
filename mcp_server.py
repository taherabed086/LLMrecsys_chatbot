"""MCP server exposing the catalog search over stdio.

Never print to stdout here: it carries the protocol. Use sys.stderr.
"""

import sys

import pandas as pd
from mcp.server.mcpserver import MCPServer

from recsys_chat.config import DATASETS
from recsys_chat.data import load_items
from recsys_chat.search import search

mcp = MCPServer("recsys-catalog")

SEARCH_COLUMNS = ["item_id", "title", "rating", "price", "score"]
MAX_RESULTS = 20  # cap so one call cannot dump the whole catalog


def _unknown_dataset(dataset: str) -> dict | None:
    if dataset in DATASETS:
        return None
    return {"error": f"unknown dataset '{dataset}'. Choose one of: {list(DATASETS)}"}


def _to_records(df: pd.DataFrame, columns: list[str]) -> list[dict]:
    """Plain dicts with NaN turned into None so the JSON stays valid."""
    kept = [c for c in columns if c in df.columns]
    return df[kept].astype(object).where(df[kept].notna(), None).to_dict("records")


@mcp.tool()
def search_catalog(dataset: str, query: str, k: int = 5) -> dict:
    """Semantic search inside one dataset.

    dataset: one of beauty, video_games, yelp, alnahal.
    query: for alnahal the query MUST be in Arabic (the catalog is Arabic and
    uses a multilingual model); for the other datasets use English.
    Returns the top k items, at most 20 (item_id, title, rating, price when the dataset
    has it, score) and a confidence level for the best match.
    """
    if error := _unknown_dataset(dataset):
        return error
    items = load_items(dataset)
    results, confidence = search(query, items, dataset, extra_text=query)
    return {
        "confidence": confidence,
        "items": _to_records(results.head(min(max(1, k), MAX_RESULTS)), SEARCH_COLUMNS),
    }


@mcp.tool()
def get_product(dataset: str, item_id: str) -> dict:
    """Returns every column of one item, or an error if the id is not found."""
    if error := _unknown_dataset(dataset):
        return error
    items = load_items(dataset)
    row = items[items["item_id"].astype(str) == str(item_id)]
    if row.empty:
        return {"error": f"item_id '{item_id}' not found in {dataset}"}
    return _to_records(row, list(row.columns))[0]


@mcp.tool()
def filter_by_price(
    dataset: str, min_price: float = 0, max_price: float | None = None
) -> dict:
    """Lists items whose price is within [min_price, max_price], cheapest first.

    Only datasets with a price column work (currently alnahal).
    """
    if error := _unknown_dataset(dataset):
        return error
    items = load_items(dataset)
    if "price" not in items.columns:
        return {"error": f"dataset '{dataset}' has no price column"}
    mask = items["price"] >= min_price
    if max_price is not None:
        mask &= items["price"] <= max_price
    found = items[mask].sort_values("price")
    return {"count": len(found), "items": _to_records(found, SEARCH_COLUMNS)}


if __name__ == "__main__":
    print("starting recsys-catalog MCP server", file=sys.stderr)
    mcp.run()
