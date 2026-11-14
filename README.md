# GitHub Hybrid RAG Assistant

Ask questions about up to **five GitHub repositories** and get answers that cite the exact files and line ranges they came from.

**Live demo (AWS EC2):** https://githubrag.43-204-233-127.sslip.io (read-only, rate-limited, pre-indexed repos)

Retrieval is **hybrid**: a code-aware TF-IDF keyword index plus MiniLM sentence embeddings. Results are **balanced across repos** with round-robin, **gated by a relevance threshold** (off-topic questions return `NOT_FOUND` before any LLM call), and answered by an LLM via **OpenRouter** with an **adaptive answer-token budget**.

```
 GitHub URLs (≤5)
      │  git clone --depth 1
      ▼
 ingest.py ── keep code/docs ── 30-line chunks (5-line overlap) ── {repo, path, lines, text}
      │
      ▼                                   cache.py: embeddings saved per (repo commit, settings)
 retriever.py
   ├─ TF-IDF   (identifier splitting + light stemming)  ─┐
   ├─ MiniLM   (all-MiniLM-L6-v2, cosine)               ─┴─ hybrid = 0.6·meaning + 0.4·keyword
   ├─ Gate 1:  repo's best chunk < 0.28  → repo excluded; no repo left → NOT_FOUND (no LLM call)
   └─ Round-robin across eligible repos → top 6
      │
      ▼
 llm.py
   ├─ fit chunks into a context budget
   ├─ adaptive max_tokens (question type, length, number of files)
   ├─ prompt: numbered sources [S1]..[S6], "cite everything, else reply NOT_FOUND"
   └─ OpenRouter chat completion → Gate 2: model says NOT_FOUND → NOT_FOUND
      │
      ▼
 rag.py (RepoAssistant)  ◄──  app.py (Flask: /api/index, /api/ask, web page)
```

## Results

Measured by [`eval/run_eval.py`](eval/run_eval.py) on 3 repos (pallets/itsdangerous 130 chunks, pallets/markupsafe 99, pallets/click 1,655: a **~17:1 real-world imbalance**) with a hand-labelled benchmark of **65 questions**. Full tables are in [`eval/results.md`](eval/results.md).

| What | Result |
|---|---|
| Retrieval Recall@6, hybrid vs keyword-only (47 labelled questions) | **98%** vs 91% |
| Off-topic questions answered `NOT_FOUND` (no LLM call) | **100%** (12/12) |
| Real questions wrongly rejected by the gate | **0%** (0/47) |
| Smaller repo's share of top-6 on cross-repo questions | **2.3/6** with round-robin vs 1.3/6 naive |
| 40:10 synthetic stress test | naive top-6 = 6:0 → round-robin = **3:3** |
| Re-index time for 1,884 chunks (embedding cache) | **47 s → 0.6 s** |
| Median search latency | ~13 ms |

**Honest notes**
- On these well-documented repos, MiniLM alone performs as well as hybrid (100% vs 98% Recall@6, within one question). Keyword search has the best MRR on exact-identifier questions (0.833). Hybrid is a robust middle ground, not a clear winner.
- The gate's margin is narrow (off-topic max 0.251, on-topic min 0.303). The threshold was placed in that gap using this benchmark, so it isn't a held-out result. Re-calibrate for very different repos.
- One cross-repo question lost a repo to the gate (click barely deals with timestamps). That's the precision/recall tradeoff of gating.

## Quick start

```bash
cd ~/Projects/github-rag
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt
cp .env.example .env          # then paste your OpenRouter key into .env
python app.py                 # open http://127.0.0.1:5050
```

Without an API key, the app still runs. You'll see the retrieved sources and scores, just no generated answer.

Other entry points:

```bash
python rag.py https://github.com/pallets/itsdangerous      # command-line Q&A
python -m pytest -q                                          # 20 tests, incl. the 40:10 stress test
python eval/run_eval.py                                      # regenerate eval/results.md
```

## Project layout

| File | Job |
|---|---|
| `config.py` | Every tunable setting in one place |
| `ingest.py` | URL validation, `git clone`, file filtering, overlapping line chunks |
| `cache.py` | Saves chunks + embeddings keyed by commit id + settings fingerprint |
| `retriever.py` | Code-aware tokenizer, TF-IDF + MiniLM scoring, gating, round-robin |
| `llm.py` | Token budget, context fitting, prompt, OpenRouter call, citation parsing |
| `rag.py` | `RepoAssistant.index()` / `.ask()`: glues it all together |
| `app.py`, `templates/index.html` | Flask API + single-page UI |
| `tests/` | Unit tests + 40:10 imbalance stress test + fake-LLM flow tests |
| `eval/` | Labelled benchmark questions, evaluation script, results |

See **[LEARN.md](LEARN.md)** for a beginner-friendly walkthrough of how every part works and why.

## Deployment

The public demo runs on one AWS EC2 free-tier instance (`t2.micro`, 1 GB RAM + swap) as a Docker container behind
Caddy, which provides automatic HTTPS. `DEMO_MODE=1` pre-indexes a fixed set of repos at startup (index shipped in the
image, so no heavy embedding on the small server), disables `/api/index`, and rate-limits questions per visitor and per
day to protect the free LLM quota. If the LLM is unavailable, answers degrade to the cited sources with a friendly note.

```bash
docker build -t github-rag .
docker run -p 5050:5050 -e DEMO_MODE=1 github-rag        # add --env-file .env for written answers
```
