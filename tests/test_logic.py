"""Unit tests for the pure logic in recsys_chat (no browser, no API)."""

import pandas as pd

from recsys_chat.search import _normalize_token, confidence_level


def test_high_confidence():
    assert confidence_level(0.6) == "high"


def test_medium_confidence():
    assert confidence_level(0.4) == "medium"


def test_low_confidence():
    assert confidence_level(0.1) == "low"


def test_no_confidence_for_zero_or_negative():
    assert confidence_level(0.0) == "none"
    assert confidence_level(-0.2) == "none"


def test_boundaries_belong_to_the_higher_level():
    # A score exactly on a threshold counts as that level
    assert confidence_level(0.55) == "high"
    assert confidence_level(0.35) == "medium"


def test_arabic_prefix_before_definite_article_is_stripped():
    assert _normalize_token("بالثوم") == _normalize_token("ثوم")
    assert _normalize_token("والعسل") == _normalize_token("عسل")


def test_arabic_words_that_only_look_prefixed_stay_intact():
    assert _normalize_token("بركة") == "بركه"
    assert _normalize_token("ورد") == "ورد"
    assert _normalize_token("والد") == "والد"
