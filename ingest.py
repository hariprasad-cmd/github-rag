# ingest.py: turns GitHub repos into a list of searchable "chunks".
#
#   GitHub URL  ->  download (git clone)  ->  pick useful files  ->  cut into chunks
#
# A chunk is a small dictionary like:
#   {
#     "id":    "pallets/itsdangerous:src/itsdangerous/signer.py:L26-55",
#     "repo":  "pallets/itsdangerous",
#     "path":  "src/itsdangerous/signer.py",
#     "start_line": 26, "end_line": 55,
#     "text":  "...the 30 lines of code...",
#     "url":   "https://github.com/pallets/itsdangerous/blob/HEAD/src/...#L26-L55",
#   }
# Everything after this file (search, LLM, citations) works on these chunks.

import re
import subprocess

import config

# A valid repo URL looks like https://github.com/<owner>/<name>
# Checking the URL strictly also keeps us safe: we only ever pass a clean
# GitHub address to the "git" command, never arbitrary text.
GITHUB_URL_PATTERN = re.compile(r"^https://github\.com/([\w.-]+)/([\w.-]+?)(?:\.git)?/?$")


def parse_github_url(url):
    """'https://github.com/pallets/itsdangerous' -> ('pallets', 'itsdangerous')."""
    match = GITHUB_URL_PATTERN.match(url.strip())
    if not match:
        raise ValueError(f"Not a GitHub repo URL: {url!r} "
                         "(expected https://github.com/<owner>/<repo>)")
    owner, name = match.group(1), match.group(2)
    return owner, name


def download_repo(url):
    """Clone a repo (latest version only) into repos/. Returns info about it."""
    owner, name = parse_github_url(url)
    slug = f"{owner}/{name}"
    # "owner__name" so two repos with the same name (different owners) don't clash
    folder = config.REPOS_FOLDER / f"{owner}__{name}"

    if not folder.exists():
        config.REPOS_FOLDER.mkdir(exist_ok=True)
        print(f"Downloading {slug} ...")
        subprocess.run(
            ["git", "clone", "--depth", "1", "--quiet",
             f"https://github.com/{owner}/{name}.git", str(folder)],
            check=True,
        )
    return {"slug": slug, "url": f"https://github.com/{slug}", "folder": folder}


def is_in_skipped_folder(path):
    for part in path.parts:
        if part in config.SKIP_FOLDERS:
            return True
    return False


def list_code_files(folder):
    """All useful files in a repo folder (code + docs), sorted."""
    files = []
    for path in folder.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(folder)
        if is_in_skipped_folder(relative):
            continue
        if path.suffix.lower() not in config.KEEP_EXTENSIONS:
            continue
        if path.stat().st_size > config.MAX_FILE_SIZE:
            continue
        files.append(path)
    return sorted(files)


def split_into_windows(lines, size=None, overlap=None):
    """Cut a list of lines into overlapping windows.

    With size=30 and overlap=5 the windows are lines 1-30, 26-55, 51-80, ...
    The overlap means a function that sits on a boundary still appears whole
    in at least one chunk.

    Returns a list of (start_line, end_line, text), with line numbers starting at 1.
    """
    size = size or config.CHUNK_LINES
    overlap = config.CHUNK_OVERLAP if overlap is None else overlap
    step = size - overlap

    windows = []
    start = 0
    while start < len(lines):
        end = min(start + size, len(lines))
        text = "\n".join(lines[start:end])
        if text.strip():                       # skip windows that are only blank lines
            windows.append((start + 1, end, text))
        if end == len(lines):
            break
        start += step
    return windows


def build_chunks(repo):
    """Turn one downloaded repo into a list of chunk dictionaries."""
    chunks = []
    for path in list_code_files(repo["folder"]):
        relative = path.relative_to(repo["folder"]).as_posix()
        text = path.read_text(encoding="utf-8", errors="ignore")
        for start, end, chunk_text in split_into_windows(text.splitlines()):
            chunks.append({
                "id": f"{repo['slug']}:{relative}:L{start}-{end}",
                "repo": repo["slug"],
                "path": relative,
                "start_line": start,
                "end_line": end,
                "text": chunk_text,
                "url": f"{repo['url']}/blob/HEAD/{relative}#L{start}-L{end}",
            })
    return chunks


# Run "python ingest.py <github-url>" to see what a repo turns into.
if __name__ == "__main__":
    import sys

    url = sys.argv[1] if len(sys.argv) > 1 else "https://github.com/pallets/itsdangerous"
    repo = download_repo(url)
    files = list_code_files(repo["folder"])
    chunks = build_chunks(repo)
    print(f"{repo['slug']}: {len(files)} files -> {len(chunks)} chunks")
    print()
    print("Example chunk:", chunks[0]["id"])
    print("-" * 60)
    print(chunks[0]["text"][:600])
