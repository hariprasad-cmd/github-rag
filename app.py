# app.py: the web app. Run:  python app.py   then open http://127.0.0.1:5050
#
# Flask maps URLs to Python functions ("routes"):
#   GET  /            -> the web page (templates/index.html)
#   GET  /api/status  -> which repos are indexed
#   POST /api/index   -> {"repos": ["https://github.com/...", ...]}   index up to 5 repos
#   POST /api/ask     -> {"question": "..."}                         get a cited answer
#
# Public demo (DEMO_MODE=1): the repos in config.DEMO_REPOS are indexed at startup,
# /api/index is switched off, and questions are rate-limited per visitor and per day.

import os
import subprocess
import threading

from flask import Flask, jsonify, render_template, request
from werkzeug.middleware.proxy_fix import ProxyFix

import config
from llm import LLMError
from rag import RepoAssistant
from ratelimit import RateLimiter

app = Flask(__name__)
if config.DEMO_MODE:
    # Behind the Caddy web server: read the visitor's real IP from the one proxy hop.
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)
assistant = RepoAssistant()
lock = threading.Lock()   # one index/ask at a time, so requests can't trip over each other
limiter = RateLimiter(config.ASK_LIMIT_PER_IP_PER_HOUR, config.ASK_LIMIT_PER_DAY)
state = {"indexing": False, "error": ""}


def index_demo_repos():
    state["indexing"] = True
    try:
        with lock:
            assistant.index(config.DEMO_REPOS)
    except Exception as e:                                    # shown on the page instead of crashing
        state["error"] = f"Indexing failed: {e}"
    finally:
        state["indexing"] = False


def highlights():
    """Headline numbers read from eval/results.json, so the page never shows hand-typed metrics."""
    import json
    try:
        r = json.loads((config.PROJECT_DIR / "eval" / "results.json").read_text())
        modes = r["modes"]
        hybrid = next(v for k, v in modes.items() if k.startswith("Hybrid"))["all"]["recall"]
        keyword = next(v for k, v in modes.items() if k.startswith("Keyword"))["all"]["recall"]
        g = r["gating"]
        return {"hybrid": hybrid, "keyword": keyword, "off_topic": g["off_topic_rejected"],
                "false_reject": g["on_topic_falsely_rejected"], "search_ms": g["median_search_ms"],
                "questions": r["counts"]["natural"] + r["counts"]["identifier"]}
    except (OSError, KeyError, ValueError, StopIteration):
        return {}


@app.get("/")
def home():
    return render_template("index.html", max_repos=config.MAX_REPOS,
                           model=config.OPENROUTER_MODEL,
                           has_key=bool(config.OPENROUTER_API_KEY), demo=config.DEMO_MODE,
                           limit_hour=config.ASK_LIMIT_PER_IP_PER_HOUR, h=highlights())


@app.get("/api/status")
def status():
    return jsonify({"repos": assistant.repo_stats, "indexing": state["indexing"], "error": state["error"]})


@app.post("/api/index")
def index_repos():
    if config.DEMO_MODE:
        return jsonify({"error": "This public demo uses a fixed set of repos."}), 403
    body = request.get_json(silent=True) or {}
    urls = body.get("repos", [])
    if not isinstance(urls, list):
        return jsonify({"error": "'repos' must be a list of URLs"}), 400
    try:
        with lock:
            stats = assistant.index(urls)
    except ValueError as e:                              # bad input: our message is safe to show
        return jsonify({"error": str(e)}), 400
    except subprocess.CalledProcessError:
        return jsonify({"error": "git clone failed. Is the repo public and the URL correct?"}), 400
    return jsonify({"repos": stats})


@app.post("/api/ask")
def ask():
    body = request.get_json(silent=True) or {}
    question = str(body.get("question", ""))[:500]
    if config.DEMO_MODE:
        if state["indexing"] or assistant.retriever is None:
            return jsonify({"error": "The demo is still indexing its repos. Try again in a minute."}), 503
        allowed, reason = limiter.allow(request.remote_addr or "unknown")
        if not allowed:
            return jsonify({"error": reason}), 429
    try:
        with lock:
            result = assistant.ask(question)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except LLMError as e:
        return jsonify({"error": str(e)}), 502
    return jsonify(result)


if config.DEMO_MODE:
    threading.Thread(target=index_demo_repos, daemon=True).start()

if __name__ == "__main__":
    # Locally: 127.0.0.1 = reachable from this computer only. In Docker set HOST=0.0.0.0.
    app.run(host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "5050")), debug=False)
