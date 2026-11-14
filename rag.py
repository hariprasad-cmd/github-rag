# rag.py: the assistant itself. Glues ingest + retriever + llm together.
#
#   index(urls):    download repos -> chunks -> build the hybrid search index
#   ask(question):  search -> (gate) -> prompt the LLM -> answer with sources
#
# The Flask web app (app.py) and the command line both just call these two methods.

import time

import numpy as np

import cache
import config
from ingest import build_chunks, download_repo, parse_github_url
from llm import (LLMError, answer_token_budget, build_messages, call_openrouter,
                 find_citations, fit_context)
from retriever import HybridRetriever, chunk_search_text, embed_texts


class RepoAssistant:
    def __init__(self, embed_fn=embed_texts, llm_fn=call_openrouter):
        # embed_fn and llm_fn can be swapped for fakes in tests
        self.embed_fn = embed_fn
        self.llm_fn = llm_fn
        self.use_cache = embed_fn is embed_texts   # never cache fake test embeddings
        self.retriever = None
        self.repo_stats = []

    # -----------------------------------------------------------------------
    def index(self, urls):
        # Clean the list: strip spaces, drop blanks and duplicates, keep order
        cleaned = []
        for url in urls:
            url = url.strip().rstrip("/")
            if url and url not in cleaned:
                cleaned.append(url)

        if not cleaned:
            raise ValueError("Give at least one GitHub repo URL.")
        if len(cleaned) > config.MAX_REPOS:
            raise ValueError(f"At most {config.MAX_REPOS} repos (you gave {len(cleaned)}).")
        for url in cleaned:
            parse_github_url(url)       # fail fast on a bad URL, before downloading anything

        all_chunks, all_vectors, stats = [], [], []
        for url in cleaned:
            started = time.perf_counter()
            repo = download_repo(url)

            saved = cache.load(repo) if self.use_cache else None
            if saved:
                chunks, vectors = saved
            else:
                chunks = build_chunks(repo)
                if not chunks:
                    raise ValueError(f"{repo['slug']} has no code or doc files to index.")
                vectors = self.embed_fn([chunk_search_text(c) for c in chunks])
                if self.use_cache:
                    cache.save(repo, chunks, vectors)

            stats.append({"repo": repo["slug"], "chunks": len(chunks),
                          "cached": bool(saved),
                          "seconds": round(time.perf_counter() - started, 1)})
            all_chunks.extend(chunks)
            all_vectors.append(np.asarray(vectors))

        # TF-IDF is rebuilt every time (it's fast, and its word statistics depend
        # on WHICH repos are indexed together). Embeddings come from above.
        self.retriever = HybridRetriever(all_chunks, embed_fn=self.embed_fn,
                                         embeddings=np.vstack(all_vectors))
        self.repo_stats = stats
        return stats

    # -----------------------------------------------------------------------
    def ask(self, question):
        question = question.strip()
        if not question:
            raise ValueError("Ask a question.")
        if self.retriever is None:
            raise ValueError("Index some repos first.")

        result = self.retriever.search(question)

        # Gate 1: nothing relevant enough, so don't even call the LLM
        if not result["found"]:
            return {
                "status": config.NOT_FOUND,
                "reason": "No chunk scored above the relevance threshold "
                          f"({config.RELEVANCE_THRESHOLD}); best was {result['best_score']:.2f}.",
                "answer": "I couldn't find anything about that in the indexed repositories.",
                "sources": [],
                "best_score": round(result["best_score"], 4),
            }

        hits = fit_context(result["hits"])
        budget = answer_token_budget(question, hits)
        sources = [{
            "label": f"S{n}",
            "repo": h["repo"], "path": h["path"],
            "lines": f"{h['start_line']}-{h['end_line']}",
            "url": h["url"], "score": h["score"],
            "semantic": h["semantic"], "keyword": h["keyword"],
            "cited": False,
        } for n, h in enumerate(hits, start=1)]

        base = {"sources": sources, "token_budget": budget,
                "best_score": round(result["best_score"], 4),
                "repos_used": result["repos_used"]}

        if self.llm_fn is call_openrouter and not config.OPENROUTER_API_KEY:
            return {**base, "status": "NO_API_KEY",
                    "answer": "Retrieval worked (sources below), but no OPENROUTER_API_KEY "
                              "is set in .env, so no answer was generated."}

        extra = config.REASONING_EXTRA_TOKENS if config.LLM_REASONING_EFFORT else 0
        try:
            reply = self.llm_fn(build_messages(question, hits), budget + extra)
        except LLMError as e:
            # Graceful degradation: the AI is down or out of quota, but retrieval still works,
            # so show the sources with a friendly note instead of a raw error.
            busy = "429" in str(e)
            return {**base, "status": "LLM_ERROR",
                    "answer": ("The AI answer limit for today has been reached. " if busy else
                               "The AI model is unavailable right now. ") + "The matching sources are below."}
        text = reply["text"]

        # Gate 2: the LLM read the sources and says they don't answer it
        if not text:   # an empty reply is an LLM failure (e.g. reasoning used up the tokens), not an answer
            return {**base, "status": "LLM_ERROR",
                    "answer": "The model returned no answer. The matching sources are below."}
        if text.upper().startswith(config.NOT_FOUND):
            return {**base, "status": config.NOT_FOUND,
                    "reason": "The model said the retrieved sources don't answer this.",
                    "answer": "The closest code I found doesn't answer that question."}

        for n in find_citations(text):
            if 1 <= n <= len(sources):
                sources[n - 1]["cited"] = True

        return {**base, "status": "OK", "answer": text,
                "model": reply.get("model"),
                "truncated": reply.get("finish_reason") == "length",
                "usage": reply.get("usage", {})}


# Command-line version:  python rag.py https://github.com/owner/repo [more urls...]
if __name__ == "__main__":
    import sys

    urls = sys.argv[1:] or ["https://github.com/pallets/itsdangerous"]
    assistant = RepoAssistant()
    print("Indexing...")
    for s in assistant.index(urls):
        print(f"  {s['repo']}: {s['chunks']} chunks, {s['seconds']}s"
              + (" (from cache)" if s["cached"] else ""))

    print("\nAsk a question (empty line to quit).")
    while True:
        question = input("\n> ").strip()
        if not question:
            break
        out = assistant.ask(question)
        print(f"\n[{out['status']}] {out['answer']}")
        for s in out["sources"]:
            mark = "*" if s["cited"] else " "
            print(f" {mark}[{s['label']}] {s['repo']}/{s['path']}:{s['lines']}  score={s['score']}")
