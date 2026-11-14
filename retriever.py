# retriever.py: finds the chunks that best answer a question.
#
# Three ideas live in this file:
#
# 1. HYBRID SCORING. Every chunk gets two scores:
#      keyword score  (TF-IDF):  "does the chunk use the same WORDS as the question?"
#      meaning score  (MiniLM):  "is the chunk ABOUT the same thing as the question?"
#    and we blend them:  hybrid = 0.6 * meaning + 0.4 * keyword
#
# 2. RELEVANCE GATING. If even the best chunk scores too low, the honest answer is
#    "not found". We return found=False, and the LLM is never called.
#
# 3. ROUND-ROBIN BALANCING. A big repo has many more chunks than a small one, so
#    a plain "top 6" list can be all from the big repo. Instead we take turns:
#    best of repo A, best of repo B, 2nd best of A, 2nd best of B, ...

import re

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

import config


# ---------------------------------------------------------------------------
# Keyword side: TF-IDF with a code-aware tokenizer
# ---------------------------------------------------------------------------

# Splits "getUserName" -> get, User, Name   and   "HTTPServer" -> HTTP, Server
CAMEL_CASE_PARTS = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")


def light_stem(word):
    """Cut common English endings so word forms match each other.

    files -> file, parse / parsed / parsing / parses -> pars, loaded -> load,
    entries -> entry, expire / expired / expires -> expir
    Only the ending changes; short words (4 letters or fewer) are left alone.
    """
    if len(word) <= 4:
        return word
    if word.endswith("ies"):
        word = word[:-3] + "y"                                  # entries -> entry
    elif word.endswith("ing") and len(word) - 3 >= 4:
        word = word[:-3]                                        # loading -> load (string stays)
    elif word.endswith("ed") and not word.endswith("eed") and len(word) - 2 >= 3:
        word = word[:-2]                                        # parsed -> pars
    elif word.endswith(("ches", "shes")) or (word.endswith("es") and word[-3] in "sxz"):
        word = word[:-2]                                        # classes -> class
    elif word.endswith("s") and not word.endswith(("ss", "us", "is")):
        word = word[:-1]                                        # files -> file (status stays)
    if word.endswith("e") and len(word) > 4:
        word = word[:-1]                                        # parse -> pars
    return word


def code_tokenizer(text):
    """Break text into search words, understanding code naming styles.

    'load_user_config' -> ['load_user_config', 'load', 'user', 'config']
    'parseJSONResponse' -> ['parsejsonresponse', 'pars', 'json', 'respons']

    So a question about "user config" can match the identifier load_user_config,
    and "parsing" matches "parse" (both become "pars" after light_stem).
    """
    tokens = []
    for word in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text):
        whole = word.lower().strip("_")
        if len(whole) > 1 and whole not in ENGLISH_STOP_WORDS:
            tokens.append(light_stem(whole))
        for piece in word.split("_"):
            parts = CAMEL_CASE_PARTS.findall(piece)
            if len(parts) <= 1 and piece.lower() == whole:
                continue                      # a plain word, already added
            for part in parts:
                part = part.lower()
                if len(part) > 1 and part not in ENGLISH_STOP_WORDS:
                    tokens.append(light_stem(part))
    return tokens


# ---------------------------------------------------------------------------
# Meaning side: MiniLM sentence embeddings
# ---------------------------------------------------------------------------

_model = None   # loaded once, on first use (loading takes a few seconds)


def embed_texts(texts):
    """Turn texts into vectors (lists of 384 numbers) that capture their meaning.

    normalize_embeddings=True makes every vector length 1, so a simple dot
    product between two vectors IS their cosine similarity (-1 to 1).
    """
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(config.EMBEDDING_MODEL)
    return _model.encode(list(texts), batch_size=64, normalize_embeddings=True,
                         show_progress_bar=False)


def chunk_search_text(chunk):
    # Include the file path: "auth/login.py" is a strong hint about the content.
    return f"{chunk['path']}\n{chunk['text']}"


# ---------------------------------------------------------------------------
# Round-robin balancing
# ---------------------------------------------------------------------------

def round_robin(ranked_lists, k):
    """Take items from several ranked lists in turns until we have k.

    ranked_lists: a list of lists, each already sorted best-first
                  e.g. [[a1, a2, a3, ...], [b1, b2]]
    round_robin(..., k=4)  ->  [a1, b1, a2, b2]
    round_robin(..., k=5)  ->  [a1, b1, a2, b2, a3]   (B ran out, A continues)
    """
    queues = [list(items) for items in ranked_lists]
    picked = []
    while len(picked) < k and any(queues):
        for queue in queues:
            if queue and len(picked) < k:
                picked.append(queue.pop(0))
    return picked


# ---------------------------------------------------------------------------
# The retriever
# ---------------------------------------------------------------------------

class HybridRetriever:
    def __init__(self, chunks, embed_fn=embed_texts, embeddings=None):
        # embeddings: optional precomputed vectors (from the disk cache), one per chunk
        if not chunks:
            raise ValueError("No chunks to index. Did the repos contain any code files?")
        self.chunks = chunks
        self.embed_fn = embed_fn
        texts = [chunk_search_text(c) for c in chunks]

        # Keyword index: one row per chunk, one column per word in the vocabulary.
        self.vectorizer = TfidfVectorizer(
            tokenizer=code_tokenizer, lowercase=False, token_pattern=None,
            sublinear_tf=True,   # a word used 20 times isn't 20x as important
        )
        self.keyword_matrix = self.vectorizer.fit_transform(texts)

        # Meaning index: one 384-number vector per chunk. This is the slow part,
        # which is why rag.py caches it on disk.
        if embeddings is None:
            embeddings = embed_fn(texts)
        self.embeddings = np.asarray(embeddings)

    def score(self, question, semantic_weight=None):
        """Score every chunk against the question. Returns three arrays.

        semantic_weight lets the evaluation compare keyword-only (0.0),
        meaning-only (1.0) and hybrid (default 0.6) on the same index.
        """
        w = config.SEMANTIC_WEIGHT if semantic_weight is None else semantic_weight
        # TF-IDF rows are already length-1, so matrix @ question = cosine similarity
        q_keywords = self.vectorizer.transform([question])
        keyword = (self.keyword_matrix @ q_keywords.T).toarray().ravel()

        q_meaning = np.asarray(self.embed_fn([question]))[0]
        semantic = np.clip(self.embeddings @ q_meaning, 0, None)   # ignore negatives

        hybrid = w * semantic + (1 - w) * keyword
        return hybrid, semantic, keyword

    def naive_top_k(self, question, k=config.TOP_K, semantic_weight=None):
        """Plain 'best k chunks overall', no balancing. Used to show the difference."""
        hybrid, _, _ = self.score(question, semantic_weight)
        return [self.chunks[i] for i in np.argsort(-hybrid)[:k]]

    def search(self, question, k=config.TOP_K, threshold=config.RELEVANCE_THRESHOLD,
               floor=config.CHUNK_FLOOR, semantic_weight=None):
        hybrid, semantic, keyword = self.score(question, semantic_weight)
        best_first = np.argsort(-hybrid)

        # Group chunk positions by repo, keeping best-first order inside each repo.
        by_repo = {}
        for i in best_first:
            by_repo.setdefault(self.chunks[i]["repo"], []).append(int(i))

        best_score = float(hybrid[best_first[0]])

        # Gate 1: a repo only takes part if its BEST chunk clears the threshold.
        eligible = [repo for repo, idxs in by_repo.items() if hybrid[idxs[0]] >= threshold]
        if not eligible:
            return {"found": False, "best_score": best_score, "hits": [],
                    "repos_used": []}

        # Gate 2: inside an eligible repo, drop chunks below the floor.
        # (by_repo was built best-first, so `eligible` is already ordered by best score)
        ranked_lists = [[i for i in by_repo[repo] if hybrid[i] >= floor] for repo in eligible]

        picked = round_robin(ranked_lists, k)
        picked.sort(key=lambda i: -hybrid[i])     # present the final set best-first

        hits = []
        for i in picked:
            hit = dict(self.chunks[i])
            hit["score"] = round(float(hybrid[i]), 4)
            hit["semantic"] = round(float(semantic[i]), 4)
            hit["keyword"] = round(float(keyword[i]), 4)
            hits.append(hit)
        return {"found": True, "best_score": best_score, "hits": hits,
                "repos_used": eligible}
