import pytest

import config
from llm import answer_token_budget, find_citations, fit_context
from rag import RepoAssistant
from tests.conftest import imbalanced_chunks


def hits(paths):
    return [{"path": p, "text": "x" * 400} for p in paths]


# --- adaptive token budget -----------------------------------------------------

def test_explain_questions_get_more_room_than_lookups():
    h = hits(["a.py", "b.py"])
    lookup = answer_token_budget("Which file defines BadSignature?", h)
    explain = answer_token_budget("Explain how signing and verification work step by step", h)
    assert lookup < explain


def test_budget_always_stays_inside_limits():
    assert answer_token_budget("where?", []) >= config.MIN_ANSWER_TOKENS
    huge = answer_token_budget("explain " * 300, hits([f"f{i}.py" for i in range(50)]))
    assert huge == config.MAX_ANSWER_TOKENS


def test_more_distinct_files_means_bigger_budget():
    q = "How does it work?"
    assert answer_token_budget(q, hits(["a.py"])) < answer_token_budget(q, hits(["a.py", "b.py", "c.py"]))


# --- context fitting and citations ---------------------------------------------

def test_fit_context_respects_limit_but_keeps_at_least_one():
    many = hits([f"f{i}.py" for i in range(20)])            # ~130 tokens each
    assert len(fit_context(many, max_tokens=300)) == 2
    assert len(fit_context(many, max_tokens=1)) == 1


def test_find_citations():
    assert find_citations("Uses HMAC [S1]. Expiry is checked [S2][S4], see [S3, S5].") == {1, 2, 3, 4, 5}
    assert find_citations("no citations here [link]") == set()


# --- full ask() flow with a fake LLM ---------------------------------------------

class FakeLLM:
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def __call__(self, messages, max_tokens):
        self.calls.append((messages, max_tokens))
        return {"text": self.reply, "finish_reason": "stop", "model": "fake"}


def assistant_with(llm, imbalanced_retriever):
    a = RepoAssistant(llm_fn=llm)
    a.retriever = imbalanced_retriever       # skip downloading: reuse the test index
    return a


def test_answer_marks_cited_sources(imbalanced_retriever):
    llm = FakeLLM("Config is parsed with yaml.safe_load [S1] or json.load [S2].")
    out = assistant_with(llm, imbalanced_retriever).ask("How are configuration files parsed and loaded?")
    assert out["status"] == "OK"
    assert [s["cited"] for s in out["sources"]][:3] == [True, True, False]
    prompt = llm.calls[0][0][1]["content"]
    assert "[S1]" in prompt and "Question:" in prompt


def test_llm_not_found_becomes_not_found_status(imbalanced_retriever):
    llm = FakeLLM("NOT_FOUND")
    out = assistant_with(llm, imbalanced_retriever).ask("How are configuration files parsed and loaded?")
    assert out["status"] == "NOT_FOUND"


def test_off_topic_question_never_calls_the_llm(imbalanced_retriever):
    llm = FakeLLM("should not be used")
    out = assistant_with(llm, imbalanced_retriever).ask("Who won the football world cup?")
    assert out["status"] == "NOT_FOUND"
    assert llm.calls == []


# --- input validation (no network needed) ------------------------------------------

def test_index_rejects_more_than_five_repos():
    urls = [f"https://github.com/acme/repo{i}" for i in range(6)]
    with pytest.raises(ValueError, match="At most 5"):
        RepoAssistant().index(urls)


def test_index_rejects_non_github_urls_before_downloading():
    with pytest.raises(ValueError, match="Not a GitHub repo URL"):
        RepoAssistant().index(["https://github.com/pallets/click", "https://example.com/x/y"])


def test_empty_llm_reply_is_an_error_not_not_found(imbalanced_retriever):
    out = assistant_with(FakeLLM(""), imbalanced_retriever).ask("How are configuration files parsed and loaded?")
    assert out["status"] == "LLM_ERROR" and out["sources"]


def test_llm_outage_degrades_to_sources_with_a_friendly_note(imbalanced_retriever):
    from llm import LLMError

    def quota_exceeded(messages, max_tokens):
        raise LLMError("OpenRouter error 429: Rate limit exceeded: free-models-per-day")
    out = assistant_with(quota_exceeded, imbalanced_retriever).ask("How are configuration files parsed and loaded?")
    assert out["status"] == "LLM_ERROR" and out["sources"]
    assert "limit for today" in out["answer"] and "429" not in out["answer"]
