from collections import Counter

from ingest import parse_github_url, split_into_windows
from retriever import HybridRetriever, code_tokenizer, round_robin
from tests.conftest import make_chunk

QUESTION = "How are configuration files parsed and loaded?"


# --- small pure functions ----------------------------------------------------

def test_round_robin_takes_turns():
    assert round_robin([["a1", "a2", "a3"], ["b1", "b2"]], 4) == ["a1", "b1", "a2", "b2"]


def test_round_robin_continues_when_one_list_runs_out():
    assert round_robin([["a1", "a2", "a3", "a4"], ["b1"]], 5) == ["a1", "b1", "a2", "a3", "a4"]


def test_code_tokenizer_splits_identifiers():
    tokens = code_tokenizer("def load_user_config(): parseJSONResponse")
    for expected in ["load_user_config", "load", "user", "config", "pars", "json", "respons"]:
        assert expected in tokens


def test_word_forms_match_after_stemming():
    assert code_tokenizer("files parsed loading entries") == code_tokenizer("file parse load entry")
    assert code_tokenizer("class") == ["class"]


def test_windows_overlap_and_number_lines_from_one():
    lines = [f"line {i}" for i in range(1, 61)]          # 60 lines
    windows = split_into_windows(lines, size=30, overlap=5)
    assert [(s, e) for s, e, _ in windows] == [(1, 30), (26, 55), (51, 60)]


def test_github_url_validation():
    assert parse_github_url("https://github.com/pallets/click.git") == ("pallets", "click")
    for bad in ["https://gitlab.com/a/b", "--upload-pack=evil", "github.com/a/b", "https://github.com/a"]:
        try:
            parse_github_url(bad)
            raise AssertionError(f"accepted {bad}")
        except ValueError:
            pass


# --- the 40:10 imbalance stress test -----------------------------------------

def test_naive_top_k_is_dominated_by_the_big_repo(imbalanced_retriever):
    """Shows the PROBLEM exists: without balancing, the small repo disappears."""
    repos = Counter(c["repo"] for c in imbalanced_retriever.naive_top_k(QUESTION, k=6))
    assert repos["acme/small"] == 0, repos


def test_round_robin_gives_the_small_repo_a_fair_share(imbalanced_retriever):
    """Shows the FIX works: 40:10 chunks in, 3:3 results out."""
    result = imbalanced_retriever.search(QUESTION, k=6)
    assert result["found"]
    repos = Counter(h["repo"] for h in result["hits"])
    assert repos == {"acme/big": 3, "acme/small": 3}, repos


def test_balancing_never_forces_in_an_irrelevant_repo():
    """Fairness only applies to repos that are actually relevant."""
    big = [make_chunk("acme/big", i, f"def load_config_file_{i}(path):\n"
                      f"    \"\"\"Parse the configuration file and load settings.\"\"\"\n"
                      f"    return yaml.safe_load(open(path))") for i in range(40)]
    images = [make_chunk("acme/images", i, f"def resize_thumbnail_{i}(img, width):\n"
                         f"    \"\"\"Scale a PNG image down to a thumbnail.\"\"\"\n"
                         f"    return img.resize((width, width))") for i in range(10)]
    result = HybridRetriever(big + images).search(QUESTION, k=6)
    assert {h["repo"] for h in result["hits"]} == {"acme/big"}


# --- relevance gating ----------------------------------------------------------

def test_off_topic_question_is_not_found(imbalanced_retriever):
    result = imbalanced_retriever.search("What is a good recipe for chocolate cake?")
    assert result["found"] is False
    assert result["hits"] == []
