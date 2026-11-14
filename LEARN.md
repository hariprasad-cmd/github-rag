# Learning guide: how this project works, from zero

Read this top to bottom with the code open next to it. Every section points at the file and function to look at. You don't need to understand every line of Python. Aim to be able to **explain what each part does and why it exists**. That's what interviews test.

---

## 0. The big picture: an open-book exam

RAG = **R**etrieval-**A**ugmented **G**eneration = "look it up, then answer."

| Exam analogy | In this project | File |
|---|---|---|
| The textbook | Code from up to 5 GitHub repos | `ingest.py` |
| Cutting it into pages | 30-line chunks | `ingest.py` |
| Finding the right pages | Hybrid search | `retriever.py` |
| "This isn't in the book" | `NOT_FOUND` gating | `retriever.py`, `rag.py` |
| Writing the answer, citing pages | LLM prompt with `[S1]` sources | `llm.py` |
| The exam room | Flask web app | `app.py` |
| Grading the student | Evaluation benchmark | `eval/run_eval.py` |

Why not just ask the LLM directly? It has never seen *your* repos, it can't cite line numbers, and it will confidently make things up. RAG gives it the right material and forces it to show its sources.

**Why no LangGraph or LangChain?** Those frameworks help when an AI has to loop, decide and call tools across many steps (an "agent"). This project is a straight pipeline with one LLM call. Plain Python keeps every step visible, so you can explain each one.

---

## 1. Ingest: `ingest.py`

**`parse_github_url()`** uses a *regular expression* (a text pattern) to accept only `https://github.com/<owner>/<repo>`. This is also a **security** check: user input goes into a `git` command, and a strict pattern means nobody can sneak in something like `--upload-pack=evil`.

**`download_repo()`** runs `git clone --depth 1`. *Depth 1* = only the latest version, not years of history, so it's much faster.

**`list_code_files()`** keeps code and docs (`.py`, `.md`, `.js`, …) and skips `.git`, `node_modules`, and files over 200 KB (usually generated, not written by people).

**`split_into_windows()`** cuts a file into **30-line chunks with 5 lines of overlap**: lines 1–30, 26–55, 51–80…
- *Why chunks at all?* Search works better on small focused pieces, and you can only paste so much into an LLM prompt.
- *Why 30 lines?* MiniLM only reads about 256 tokens (~25–30 lines of code) and ignores the rest. Bigger chunks would be half-invisible to it.
- *Why overlap?* A function that sits on a boundary would otherwise be split in half and found in neither chunk.

Each chunk keeps its **repo, path, start/end line and a GitHub URL**. That metadata is what makes citations possible later.

---

## 2. Two ways to search: `retriever.py`

### Keyword search: TF-IDF
Picture a giant table: one row per chunk, one column per word. Each cell holds a score:
- **TF (term frequency):** how often the word appears in this chunk.
- **IDF (inverse document frequency):** how *rare* the word is across all chunks. "the" or "return" appear everywhere, so they're worth little. "itsdangerous" or "striptags" are rare, so they're worth a lot.

The question becomes a row the same way, and we compare rows with **cosine similarity** (0 = nothing in common, 1 = identical).

**Code-aware tokenizer (`code_tokenizer`).** Ordinary text tools would see `load_user_config` as one strange word. Ours also produces `load`, `user`, `config`, and splits camelCase (`parseJSONResponse` → `pars`, `json`, `respons`). A question about "user config" can now match that function.

**Light stemming (`light_stem`).** Without it, `files` ≠ `file` and `parsed` ≠ `parse`. The 40:10 test actually *failed* until this was added, because the small repo said "config file" and the question said "configuration files". Keep that story for interviews: a test caught a real weakness.

### Meaning search: MiniLM embeddings
**`embed_texts()`** turns any text into a list of **384 numbers** (an *embedding*). Texts with similar meaning get similar numbers, even with no words in common: "sign in" ends up near "login". Similarity is again cosine, which with normalized vectors is just a dot product (`embeddings @ question`).

`all-MiniLM-L6-v2` is small (~90 MB), free, and runs on your laptop. No API needed.

### Hybrid: `score()`
```
hybrid = 0.6 × meaning + 0.4 × keywords
```
Each method covers the other's blind spot. Keywords nail exact names (`CliRunner`) but miss paraphrases. Meaning handles paraphrases but can blur exact identifiers.

---

## 3. Relevance gating and `NOT_FOUND`: `search()` in `retriever.py`, `ask()` in `rag.py`

There are two safety nets:
1. **Score gate (before the LLM):** if the best chunk scores under **0.28**, return `NOT_FOUND` and never call the LLM. That saves money and prevents made-up answers.
2. **Model gate (after the LLM):** the prompt says *"if the sources don't answer it, reply exactly NOT_FOUND"*, and `rag.py` checks for that.

**How was 0.28 chosen?** The benchmark showed off-topic questions never scored above **0.251** and real ones never below **0.303**, so 0.28 sits in the gap. Setting it a little low is the safer mistake: a false "found" gets caught by gate 2, but a false "not found" just loses the answer.

The gate is applied **per repo**: a repo only joins the results if its own best chunk passes. Inside it, each chunk must pass a lower floor (0.20).

---

## 4. Round-robin balancing: `round_robin()` in `retriever.py`

**The problem:** click has 1,655 chunks and markupsafe has 99. Ask about both, and a plain "top 6" can come back 6–0 for click, simply because it has more chunks to pick from.

**The fix:** take turns. Best of repo A, best of repo B, 2nd best of A, 2nd best of B…
```
round_robin([[a1, a2, a3], [b1, b2]], k=4)  →  [a1, b1, a2, b2]
```
Balancing only applies to repos that **passed the gate**, so an irrelevant repo is never forced in (`test_balancing_never_forces_in_an_irrelevant_repo`).

**The 40:10 stress test** (`tests/test_retriever.py`): 40 chunks of config-loading code in one repo, 10 in another. Naive top-6 gives **6:0**. Round-robin gives **3:3**. The test checks both, proving the problem exists *and* that the fix works.

---

## 5. Talking to the LLM: `llm.py`

**Adaptive token budget (`answer_token_budget`).** `max_tokens` caps the answer length. A fixed cap either cuts off long explanations or wastes money on one-line answers. So the budget is:
```
250 + 8 × (words in question) + 60 × (distinct files retrieved)
    + 300 if it's "explain / how does / compare…"   − 150 if it's "which file / where is…"
clamped between 200 and 1200
```

**Context fitting (`fit_context`)** keeps the best chunks until about 6,000 tokens. A rough rule: 1 token ≈ 4 characters.

**The prompt (`build_messages`)** numbers each chunk `[S1]…[S6]` with its file and lines, and gives strict rules: cite every claim, never invent, reply `NOT_FOUND` if unsure. `temperature=0.1` keeps the model factual rather than creative.

**OpenRouter (`call_openrouter`)** is one API key for hundreds of models (Claude, GPT, Gemini, Llama…). It's a plain HTTP `POST` with a list of messages. Change `OPENROUTER_MODEL` in `.env` to switch models.

**Citations (`find_citations`)** read `[S1]`, `[S2, S4]` from the answer, and the UI marks those sources "✓ cited" with links to the exact GitHub lines.

---

## 6. The embedding cache: `cache.py`

Embedding 1,884 chunks took **47 s**. Doing that on every restart is wasteful, so we save the vectors to disk. The cache key is:
- the repo's **git commit id**, so new code means a new cache entry automatically, and
- a **fingerprint of the settings** (model, chunk size…), so changing a setting can never load stale vectors.

The result: **47 s → 0.6 s**. TF-IDF is still rebuilt each time because it's fast and its word statistics depend on *which* repos are indexed together.

---

## 7. The web app: `app.py` + `templates/index.html`

Flask maps URLs to functions:
- `POST /api/index` with `{"repos": [...]}` calls `assistant.index()`
- `POST /api/ask` with `{"question": "..."}` calls `assistant.ask()`

The page is plain HTML and JavaScript calling those two endpoints. Answer text is **escaped** before display, so code containing `<script>` shows as text and can't run in your browser.

---

## 8. Tests: `tests/`

`python -m pytest -q` runs 20 tests. Some ideas worth knowing:
- **Fakes:** `FakeLLM` stands in for OpenRouter, so tests are free, fast and predictable. It also lets us *prove* the LLM is never called for off-topic questions (`llm.calls == []`).
- **Fixtures** (`conftest.py`) build the test index once and share it.
- Tests check **behaviour**, not just "no crash": exact 3:3 balance, budget ordering, citations parsed.

---

## 9. Evaluation: `eval/`

This is what separates a resume project from a tutorial. **`questions.json`** has 65 questions:
- 32 plain-English and 15 exact-identifier questions, each with the **files that correctly answer it** (checked by searching the repos)
- 12 off-topic questions, which should get `NOT_FOUND`
- 6 cross-repo questions, to test fairness

Metrics:
- **Recall@6:** did a correct file appear anywhere in the top 6? (Did we find it at all?)
- **MRR@10 (mean reciprocal rank):** 1/position of the first correct result, averaged. First place = 1.0, second = 0.5, third = 0.33. (How *high* did we find it?)

What the numbers said, honestly:
- Hybrid **98%** vs keyword-only **91%** Recall@6.
- Meaning-only scored **100%** on this corpus: well-written docs suit embeddings. Hybrid is the safer general choice, not a proven winner here. **Saying this in an interview is a strength.** It shows you measure instead of assuming.
- The weight sweep shows 0.4–0.8 all perform similarly.

---

## 10. Try these experiments (run `python eval/run_eval.py` after each)

1. `SEMANTIC_WEIGHT = 0.0` in `config.py`: watch recall drop to keyword-only levels.
2. `CHUNK_LINES = 80`: bigger chunks mean MiniLM can't see most of each one. What happens to MRR? (This changes the cache key, so expect a re-embed.)
3. `RELEVANCE_THRESHOLD = 0.35`: how many real questions get wrongly rejected?
4. Add your own question to `questions.json` with its correct file. Does it pass?
5. In `retriever.py`, make `light_stem` return `word` unchanged. Run `pytest`. Which test fails, and why?

Undo each change afterwards.

---

## 11. Interview questions you should be able to answer

**Why hybrid instead of just embeddings?**
Embeddings handle paraphrases; keywords handle exact identifiers and rare names. On my benchmark hybrid got 98% Recall@6 vs 91% for TF-IDF alone. Embeddings alone did about as well on these docs-heavy repos, so I kept hybrid for robustness on code-heavy repos and identifier lookups, where TF-IDF had the best MRR.

**What does round-robin solve, and when could it hurt?**
Big repos crowd small ones out of the top-K. Round-robin takes turns per repo, which moved the stress test from 6:0 to 3:3 and raised the smaller repo's share on real cross-repo questions from 1.3 to 2.3 of 6. It could hurt by forcing in weak chunks, which is why only repos that pass the relevance gate take part.

**How did you pick the threshold?**
From the score distributions: off-topic max 0.251, on-topic min 0.303, so I set it in the gap, slightly low, because the LLM's own NOT_FOUND rule catches false accepts. It's calibrated on my benchmark, not held out, so it should be re-checked on very different repos.

**How do you stop hallucinations?**
Two gates (score threshold before the LLM, NOT_FOUND instruction after), a "cite every claim" prompt, low temperature, and citations the user can click to verify.

**What would you do next?**
A cross-encoder re-ranker on the top ~30 chunks; chunking by function or class (AST) instead of line windows; a larger, held-out benchmark; streaming answers; incremental re-indexing using `git diff`.

---

## 12. Glossary

| Term | Plain meaning |
|---|---|
| Chunk | A small piece of a file (30 lines here) that gets searched |
| Token | A piece of a word; ~4 characters. LLMs count and charge by tokens |
| Embedding | A list of numbers capturing a text's meaning |
| Cosine similarity | How closely two lists of numbers "point the same way" (0 to 1 here) |
| TF-IDF | Word-matching score that rewards rare, shared words |
| Top-K | The K best results (K = 6 here) |
| Recall@K | % of questions where a correct result was in the top K |
| MRR | Average of 1/rank of the first correct result |
| Threshold / gating | A minimum score below which we refuse to answer |
| Temperature | LLM randomness. Low = factual and repeatable |
| Fixture / fake | Test helpers: shared setup / a stand-in for a real service |

---

## 13. Resume bullet (every number comes from `eval/results.md`, tests, or measured timings)

**GitHub Hybrid RAG Assistant** | Python, Flask, scikit-learn, Sentence-Transformers, OpenRouter
- Built a RAG assistant that indexes up to five GitHub repositories and answers questions with line-level source citations, combining a code-aware TF-IDF index (identifier splitting, stemming) with MiniLM semantic retrieval.
- Created a 65-question labelled benchmark: hybrid retrieval reached 98% Recall@6 (vs 91% TF-IDF alone), and score-threshold gating returned NOT_FOUND for 100% of off-topic queries with 0% false rejections, before any LLM call.
- Engineered round-robin repository balancing (40:10 stress test 6:0 → 3:3; smaller repo's top-6 share 1.3 → 2.3 on a real ~17:1 corpus), an adaptive answer-token budget, and a commit-keyed embedding cache cutting re-index time from 47 s to 0.6 s.
