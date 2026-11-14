# llm.py: everything about talking to the language model (via OpenRouter).
#
#   1. answer_token_budget()  decides how long the answer is allowed to be
#   2. fit_context()          makes sure we don't paste too much code into the prompt
#   3. build_messages()       writes the prompt: numbered sources + strict rules
#   4. call_openrouter()      sends it and returns the model's reply
#   5. find_citations()       reads which sources [S1], [S2]... the answer used

import re

import requests

import config


class LLMError(Exception):
    """Something went wrong talking to OpenRouter (bad key, no credit, timeout...)."""


# ---------------------------------------------------------------------------
# 1. Adaptive answer-token budget
# ---------------------------------------------------------------------------
# A token is roughly 3/4 of a word. "max_tokens" caps how long the reply can be.
# A fixed cap is either too small (long explanations get cut off) or wasteful
# (short lookups pay for space they don't use). So we adapt it to the question.

DETAIL_PHRASES = ("explain", "how does", "how do", "walk me through", "walk through",
                  "describe", "compare", "difference", "why", "step by step",
                  "overview", "architecture", "list all")
LOOKUP_PHRASES = ("which file", "what file", "where is", "where are", "where does",
                  "is there", "does it", "what is the name", "yes or no")


def answer_token_budget(question, hits):
    q = question.lower()
    budget = 250                                    # base
    budget += 8 * len(question.split())             # longer question -> longer answer
    budget += 60 * len({h["path"] for h in hits})   # more files involved -> more to say
    if any(p in q for p in DETAIL_PHRASES):
        budget += 300                               # "explain..." needs room
    if any(p in q for p in LOOKUP_PHRASES):
        budget -= 150                               # "which file..." is a one-liner
    return max(config.MIN_ANSWER_TOKENS, min(config.MAX_ANSWER_TOKENS, budget))


# ---------------------------------------------------------------------------
# 2. Keep the prompt a sensible size
# ---------------------------------------------------------------------------

def estimate_tokens(text):
    return len(text) // 4 + 1          # rule of thumb: ~4 characters per token


def fit_context(hits, max_tokens=config.MAX_CONTEXT_TOKENS):
    """Keep the best hits until we'd go over the context limit (always keep 1)."""
    kept, used = [], 0
    for hit in hits:
        cost = estimate_tokens(hit["text"]) + 30    # +30 for the source header line
        if kept and used + cost > max_tokens:
            break
        kept.append(hit)
        used += cost
    return kept


# ---------------------------------------------------------------------------
# 3. The prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = f"""You answer questions about source code using ONLY the numbered sources provided.

Rules:
- Every factual sentence must cite its source(s) with tags like [S1] or [S2][S3].
- If the sources do not contain enough information to answer, reply with exactly {config.NOT_FOUND} and nothing else.
- Never invent functions, files, parameters or behaviour that the sources don't show.
- Be concise. Include a short code snippet only when it genuinely helps."""


def build_messages(question, hits):
    parts = ["Sources:\n"]
    for n, hit in enumerate(hits, start=1):
        parts.append(f"[S{n}] {hit['repo']}/{hit['path']} (lines {hit['start_line']}-{hit['end_line']})")
        parts.append("```")
        parts.append(hit["text"])
        parts.append("```\n")
    parts.append(f"Question: {question}")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "\n".join(parts)},
    ]


# ---------------------------------------------------------------------------
# 4. Calling OpenRouter
# ---------------------------------------------------------------------------
# OpenRouter gives one API for hundreds of models. Its format is the standard
# "chat completions" format: send a list of messages, get a message back.

def call_openrouter(messages, max_tokens):
    if not config.OPENROUTER_API_KEY:
        raise LLMError("OPENROUTER_API_KEY is not set. Add it to the .env file.")
    try:
        response = requests.post(
            config.OPENROUTER_URL,
            headers={"Authorization": f"Bearer {config.OPENROUTER_API_KEY}"},
            json={
                "model": config.OPENROUTER_MODEL,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": 0.1,          # low = stick to the facts, little creativity
                **({"reasoning": {"effort": config.LLM_REASONING_EFFORT}} if config.LLM_REASONING_EFFORT else {}),
            },
            timeout=90,
        )
    except requests.RequestException as e:
        raise LLMError(f"Could not reach OpenRouter: {e}") from e

    if response.status_code != 200:
        raise LLMError(f"OpenRouter error {response.status_code}: {response.text[:300]}")

    data = response.json()
    choice = data["choices"][0]
    return {
        "text": (choice["message"].get("content") or "").strip(),
        "finish_reason": choice.get("finish_reason"),   # "length" = hit max_tokens
        "model": data.get("model", config.OPENROUTER_MODEL),
        "usage": data.get("usage", {}),
    }


# ---------------------------------------------------------------------------
# 5. Which sources did the answer cite?
# ---------------------------------------------------------------------------

def find_citations(answer_text):
    """'... [S1] ... [S2, S4]' -> {1, 2, 4}"""
    cited = set()
    for bracket in re.findall(r"\[([^\]]*)\]", answer_text):
        for number in re.findall(r"S(\d+)", bracket):
            cited.add(int(number))
    return cited
