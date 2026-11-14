# config.py: every setting for the project in one place.
#
# If you want to experiment (bigger chunks, stricter relevance, a different
# LLM), this is the only file you need to change.

import os
from pathlib import Path

from dotenv import load_dotenv

# PROJECT_DIR = the folder this file lives in. Building every other path from
# it means the app works no matter which folder you run it from.
PROJECT_DIR = Path(__file__).resolve().parent

# Read secret settings (like the API key) from the .env file into os.environ.
load_dotenv(PROJECT_DIR / ".env")


# --- Ingestion: getting repos in --------------------------------------------
REPOS_FOLDER = PROJECT_DIR / "repos"
CACHE_FOLDER = PROJECT_DIR / "index_cache"   # saved chunks + embeddings per repo
MAX_REPOS = 5                      # the "up to five repositories" limit

KEEP_EXTENSIONS = {".py", ".md", ".rst", ".txt", ".js", ".jsx", ".ts", ".tsx",
                   ".java", ".go", ".rs", ".rb", ".php", ".c", ".h", ".cpp",
                   ".cs", ".kt", ".swift", ".toml", ".yaml", ".yml", ".cfg", ".sh"}
SKIP_FOLDERS = {".git", "node_modules", "__pycache__", ".venv", "venv",
                "dist", "build", ".tox", ".mypy_cache", "vendor"}
MAX_FILE_SIZE = 200_000            # bytes; bigger files are usually generated

# --- Chunking: cutting files into searchable pieces --------------------------
CHUNK_LINES = 30                   # lines per chunk
CHUNK_OVERLAP = 5                  # lines shared between neighbouring chunks

# --- Retrieval: finding the right chunks --------------------------------------
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SEMANTIC_WEIGHT = 0.6              # hybrid = 0.6 * meaning + 0.4 * keywords
KEYWORD_WEIGHT = 1 - SEMANTIC_WEIGHT
TOP_K = 6                          # how many chunks we send to the LLM

# Relevance gating (calibrated on real repos, see eval/results.md and LEARN.md):
#   - a REPO is allowed into the answer only if its best chunk scores at least this.
#     Off-topic questions topped out at 0.25 and real ones bottomed out at 0.30,
#     so 0.28 sits in the middle of that gap. Erring low is safer: if something
#     irrelevant slips through, the LLM's own NOT_FOUND rule is a second safety net.
RELEVANCE_THRESHOLD = 0.28
#   - once a repo is allowed in, each of its chunks must still score at least this
CHUNK_FLOOR = 0.20

# --- LLM (OpenRouter) --------------------------------------------------------
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "anthropic/claude-haiku-5.5")

# Adaptive answer budget: the LLM may write between MIN and MAX tokens.
MIN_ANSWER_TOKENS = 200
MAX_ANSWER_TOKENS = 1200
# Cap on how much retrieved code we paste into the prompt (rough tokens).
MAX_CONTEXT_TOKENS = 6000
# "Reasoning" models think in hidden tokens that count against max_tokens. Low effort keeps that
# short, and we add room for it. Models without reasoning ignore this. "" = don't send it.
LLM_REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "low")
REASONING_EXTRA_TOKENS = 800

NOT_FOUND = "NOT_FOUND"

# --- Public demo (read-only) --------------------------------------------------
# DEMO_MODE=1: the repos below are indexed at startup and visitors can only ask
# questions. Indexing arbitrary repos is switched off, because it would let anyone
# make the server download and process large repos.
DEMO_MODE = os.getenv("DEMO_MODE", "") == "1"
DEMO_REPOS = [u.strip() for u in os.getenv(
    "DEMO_REPOS",
    "https://github.com/pallets/itsdangerous,https://github.com/pallets/markupsafe,https://github.com/pallets/click",
).split(",") if u.strip()]
# Rate limits protect the LLM quota on a public server: per visitor, and for everyone per day.
ASK_LIMIT_PER_IP_PER_HOUR = int(os.getenv("ASK_LIMIT_PER_IP_PER_HOUR", "10"))
ASK_LIMIT_PER_DAY = int(os.getenv("ASK_LIMIT_PER_DAY", "40"))
