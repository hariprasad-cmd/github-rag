# cache.py: saves each repo's chunks + embeddings to disk so re-indexing is instant.
#
# Computing embeddings is the slow part of indexing (about a minute for a
# ~1,700-chunk repo on a laptop). The result only changes when:
#   - the repo's code changes          -> we include the git commit id in the key
#   - our chunking/model settings change -> we include a fingerprint of them in the key
# If neither changed, we load the saved result instead of recomputing it.

import hashlib
import json
import subprocess

import numpy as np

import config


def repo_commit(folder):
    """The exact git commit we downloaded, e.g. '3f9c2e1a...'."""
    result = subprocess.run(["git", "-C", str(folder), "rev-parse", "HEAD"],
                            capture_output=True, text=True, check=True)
    return result.stdout.strip()


def settings_fingerprint():
    """A short code that changes whenever a setting that affects the index changes."""
    settings = json.dumps({
        "model": config.EMBEDDING_MODEL,
        "chunk_lines": config.CHUNK_LINES,
        "overlap": config.CHUNK_OVERLAP,
        "extensions": sorted(config.KEEP_EXTENSIONS),
        "skip": sorted(config.SKIP_FOLDERS),
        "max_size": config.MAX_FILE_SIZE,
    })
    return hashlib.sha256(settings.encode()).hexdigest()[:10]


def cache_dir(repo):
    name = repo["slug"].replace("/", "__")
    return config.CACHE_FOLDER / f"{name}-{repo_commit(repo['folder'])[:12]}-{settings_fingerprint()}"


def load(repo):
    """Return (chunks, embeddings) if this exact repo+settings was indexed before, else None."""
    folder = cache_dir(repo)
    chunks_file, vectors_file = folder / "chunks.json", folder / "embeddings.npy"
    if not (chunks_file.exists() and vectors_file.exists()):
        return None
    chunks = json.loads(chunks_file.read_text())
    embeddings = np.load(vectors_file)
    if len(chunks) != len(embeddings):      # damaged cache, so ignore it
        return None
    return chunks, embeddings


def save(repo, chunks, embeddings):
    folder = cache_dir(repo)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "chunks.json").write_text(json.dumps(chunks))
    np.save(folder / "embeddings.npy", np.asarray(embeddings, dtype=np.float32))
