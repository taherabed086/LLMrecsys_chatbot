"""Tests for the parts of run_claude.py that need no API call."""

from types import SimpleNamespace

from run_claude import build_prompt, cost_usd, load_api_key, parse_ranking, score, short, target_rank, valid_ranking


def reply(text, stop="end_turn"):
    return SimpleNamespace(stop_reason=stop, content=[SimpleNamespace(type="text", text=text)])


def test_valid_ranking_accepts_a_permutation():
    assert valid_ranking(list(range(20, 0, -1)))


def test_valid_ranking_rejects_missing_duplicate_or_extra_numbers():
    assert not valid_ranking(list(range(1, 20)))
    assert not valid_ranking([1] * 20)
    assert not valid_ranking(list(range(1, 22)))
    assert not valid_ranking([str(i) for i in range(1, 21)])
    assert not valid_ranking([True] + list(range(2, 21)))


def test_parse_ranking_ok_and_failures():
    good = '{"ranking": [' + ",".join(str(i) for i in range(1, 21)) + "]}"
    assert parse_ranking(reply(good)) == (list(range(1, 21)), "ok")
    assert parse_ranking(reply("not json"))[1] == "bad_json"
    assert parse_ranking(reply('{"ranking": [1, 2]}'))[1] == "bad_ranking"
    assert parse_ranking(reply(good, stop="refusal")) == (None, "refusal")
    assert parse_ranking(reply(good, stop="max_tokens")) == (None, "max_tokens")


def test_target_rank_is_the_place_in_claudes_list():
    assert target_rank([5, 3, 9] + [x for x in range(1, 21) if x not in (5, 3, 9)], 9) == 3


def test_prompt_lists_history_and_numbered_candidates_only():
    prompt = build_prompt(["Game A", "Game B"], ["Item X", "Item Y"])
    assert "- Game A\n- Game B" in prompt
    assert "1. Item X\n2. Item Y" in prompt
    for secret in ("target", "popular", "source", "category"):
        assert secret not in prompt.lower()


def test_long_titles_are_cut():
    assert len(short("x" * 500)) == 120


def test_failed_answer_scores_zero_everywhere():
    assert score(float("nan")) == {"recall": 0.0, "ndcg": 0.0, "mrr": 0.0}
    assert score(1)["recall"] == 1.0


def test_load_api_key_env_then_file_then_none(tmp_path, monkeypatch):
    fake = tmp_path / "secrets.toml"
    fake.write_text('ANTHROPIC_API_KEY = "from-file"\n', encoding="utf-8")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert load_api_key(fake) == "from-file"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "from-env")
    assert load_api_key(fake) == "from-env"
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    assert load_api_key(tmp_path / "missing.toml") is None
    fake.write_text('OTHER = "x"\n', encoding="utf-8")
    assert load_api_key(fake) is None


def test_cost_formula_uses_sonnet_prices():
    assert cost_usd(1_000_000, 0) == 2.0
    assert cost_usd(0, 1_000_000) == 10.0
