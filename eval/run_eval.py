# eval/run_eval.py: measures how good retrieval actually is.
#
# Run from the project folder:   python eval/run_eval.py
#
# It answers four questions with numbers:
#   1. Does hybrid search beat keyword-only and meaning-only?   (Recall@6, MRR@10)
#      Measured separately for plain-English questions and for questions that
#      name an exact function/class, because the two methods are good at different things.
#   2. Which blend weight works best?                          (weight sweep)
#   3. Does the NOT_FOUND gate reject off-topic questions without rejecting real ones?
#   4. Does round-robin give smaller repos a fair share in multi-repo questions?
#
# No LLM calls are made, so it's free and repeatable. Results go to eval/results.md.

import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # import project files

import config  # noqa: E402
from rag import RepoAssistant  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parent
K = config.TOP_K


def is_relevant(chunk, item):
    return chunk["repo"] == item["repo"] and chunk["path"] in item["paths"]


def ranking_metrics(retriever, items, semantic_weight):
    """Recall@K: was a correct file anywhere in the top K?
    MRR@10: average of 1/rank of the first correct chunk (1.0 = always first; 0 if not in top 10)."""
    hits, reciprocal_ranks = 0, []
    for item in items:
        hybrid, _, _ = retriever.score(item["q"], semantic_weight)
        order = np.argsort(-hybrid)[:10]
        ranks = [r for r, i in enumerate(order, start=1) if is_relevant(retriever.chunks[i], item)]
        hits += bool(ranks) and ranks[0] <= K
        reciprocal_ranks.append(1 / ranks[0] if ranks else 0.0)
    return {"recall": hits / len(items), "mrr": statistics.mean(reciprocal_ranks)}


def main():
    data = json.loads((EVAL_DIR / "questions.json").read_text())
    assistant = RepoAssistant()
    stats = assistant.index(data["repos"])
    retriever = assistant.retriever
    natural, ident, off, cross = data["on_topic"], data["identifier"], data["off_topic"], data["cross_repo"]
    everything = natural + ident
    report = {"repos": stats, "k": K,
              "counts": {"natural": len(natural), "identifier": len(ident),
                         "off_topic": len(off), "cross_repo": len(cross)}}

    # 1. Keyword vs meaning vs hybrid, per question type ------------------------
    modes = {"Keyword only (TF-IDF)": 0.0, "Meaning only (MiniLM)": 1.0,
             f"Hybrid (weight {config.SEMANTIC_WEIGHT})": config.SEMANTIC_WEIGHT}
    report["modes"] = {name: {"natural": ranking_metrics(retriever, natural, w),
                              "identifier": ranking_metrics(retriever, ident, w),
                              "all": ranking_metrics(retriever, everything, w)}
                       for name, w in modes.items()}

    # 2. Weight sweep over all on-topic questions -------------------------------
    report["sweep"] = {w: ranking_metrics(retriever, everything, w)
                       for w in [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]}

    # 3. Gating: full pipeline (thresholds + round-robin) -----------------------
    timings, accepted, e2e_hits, rejected_off, on_scores, off_scores = [], 0, 0, 0, [], []
    for item in everything:
        t = time.perf_counter()
        res = retriever.search(item["q"])
        timings.append(time.perf_counter() - t)
        on_scores.append(res["best_score"])
        if res["found"]:
            accepted += 1
            e2e_hits += any(is_relevant(h, item) for h in res["hits"])
    for q in off:
        t = time.perf_counter()
        res = retriever.search(q)
        timings.append(time.perf_counter() - t)
        off_scores.append(res["best_score"])
        rejected_off += not res["found"]
    report["gating"] = {
        "threshold": config.RELEVANCE_THRESHOLD,
        "off_topic_rejected": rejected_off / len(off),
        "on_topic_falsely_rejected": 1 - accepted / len(everything),
        "end_to_end_recall": e2e_hits / len(everything),
        "on_topic_min_score": min(on_scores),
        "off_topic_max_score": max(off_scores),
        "median_search_ms": statistics.median(timings) * 1000,
    }

    # 4. Cross-repo fairness: naive top-K vs round-robin --------------------------
    # "minority share" = how many of the K results come from the LESS represented
    # of the repos the question is about (K/2 = perfectly fair, 0 = repo vanished).
    rows = []
    for item in cross:
        want = item["repos"]
        naive = Counter(c["repo"] for c in retriever.naive_top_k(item["q"]))
        balanced = Counter(h["repo"] for h in retriever.search(item["q"])["hits"])
        rows.append({"q": item["q"],
                     "naive_minority": min(naive[r] for r in want),
                     "rr_minority": min(balanced[r] for r in want),
                     "naive_covered": all(naive[r] for r in want),
                     "rr_covered": all(balanced[r] for r in want)})
    report["cross_repo"] = {
        "rows": rows,
        "naive_avg_minority": statistics.mean(r["naive_minority"] for r in rows),
        "rr_avg_minority": statistics.mean(r["rr_minority"] for r in rows),
        "naive_covered": statistics.mean(r["naive_covered"] for r in rows),
        "rr_covered": statistics.mean(r["rr_covered"] for r in rows),
    }

    (EVAL_DIR / "results.json").write_text(json.dumps(report, indent=2))
    write_markdown(report)


def pct(x):
    return f"{x * 100:.0f}%"


def write_markdown(r):
    n, k = r["counts"], r["k"]
    total_chunks = sum(s["chunks"] for s in r["repos"])
    lines = [
        "# Retrieval evaluation results",
        "",
        "Corpus: " + ", ".join(f"{s['repo']} ({s['chunks']} chunks)" for s in r["repos"])
        + f" = {total_chunks} chunks.",
        f"Benchmark: {n['natural']} plain-English questions + {n['identifier']} exact-identifier "
        f"questions (each with known correct files), {n['off_topic']} off-topic questions, "
        f"{n['cross_repo']} cross-repo questions. K = {k}.",
        "",
        "## 1. Retrieval quality by method",
        "",
        f"| Method | Plain-English R@{k} | MRR | Identifier R@{k} | MRR | All R@{k} | MRR |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, m in r["modes"].items():
        cells = []
        for subset in ("natural", "identifier", "all"):
            cells += [pct(m[subset]["recall"]), f"{m[subset]['mrr']:.3f}"]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "## 2. Semantic weight sweep (all on-topic questions)", "",
              f"| Semantic weight | Recall@{k} | MRR@10 |", "|---|---|---|"]
    for w, m in r["sweep"].items():
        lines.append(f"| {w} | {pct(m['recall'])} | {m['mrr']:.3f} |")
    g = r["gating"]
    lines += ["", f"## 3. Relevance gating (threshold {g['threshold']})", "",
              "| Measure | Value |", "|---|---|",
              f"| Off-topic questions correctly answered NOT_FOUND | {pct(g['off_topic_rejected'])} |",
              f"| On-topic questions wrongly rejected | {pct(g['on_topic_falsely_rejected'])} |",
              f"| End-to-end Recall@{k} (gating + balancing) | {pct(g['end_to_end_recall'])} |",
              f"| Lowest on-topic best score | {g['on_topic_min_score']:.3f} |",
              f"| Highest off-topic best score | {g['off_topic_max_score']:.3f} |",
              f"| Median search latency | {g['median_search_ms']:.0f} ms |"]
    c = r["cross_repo"]
    lines += ["", "## 4. Cross-repo fairness", "",
              f"Minority share = results (out of {k}) from the less-represented relevant repo.", "",
              "| Question | Naive top-K | Round-robin |", "|---|---|---|"]
    for row in c["rows"]:
        lines.append(f"| {row['q']} | {row['naive_minority']}/{k} | {row['rr_minority']}/{k} |")
    lines += [f"| **Average minority share** | **{c['naive_avg_minority']:.1f}/{k}** | "
              f"**{c['rr_avg_minority']:.1f}/{k}** |",
              f"| All relevant repos present | {pct(c['naive_covered'])} | {pct(c['rr_covered'])} |", ""]
    text = "\n".join(lines)
    (EVAL_DIR / "results.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
