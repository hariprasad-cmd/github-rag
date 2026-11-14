# Shared test data. pytest loads this file automatically.

import pytest

from retriever import HybridRetriever


def make_chunk(repo, n, text):
    return {"id": f"{repo}:file{n}.py:L1-10", "repo": repo, "path": f"file{n}.py",
            "start_line": 1, "end_line": 10, "text": text,
            "url": f"https://github.com/{repo}/blob/HEAD/file{n}.py#L1-L10"}


def imbalanced_chunks():
    """The 40:10 stress setup: two repos that BOTH contain config-loading code,
    but one has 4x as many chunks, and its chunks match the question slightly better."""
    big = [make_chunk("acme/big", i,
                      f"def load_config_file_{i}(path):\n"
                      f"    \"\"\"Parse the configuration file at path and load the settings.\"\"\"\n"
                      f"    with open(path) as f:\n"
                      f"        return yaml.safe_load(f)   # config loader variant {i}")
           for i in range(40)]
    small = [make_chunk("acme/small", i,
                        f"def read_settings_{i}(filename):\n"
                        f"    \"\"\"Read settings from a config file on disk.\"\"\"\n"
                        f"    return json.load(open(filename))   # settings reader {i}")
             for i in range(10)]
    return big, small


@pytest.fixture(scope="session")
def imbalanced_retriever():
    """Built once per test run (loading MiniLM takes a few seconds)."""
    big, small = imbalanced_chunks()
    return HybridRetriever(big + small)
