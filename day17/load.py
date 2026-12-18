from pathlib import Path
import re

SKIP_NAMES = {".env"}
SKIP_DIRS = {".git", "__pycache__", ".venv", "venv"}
KEEP_SUFFIXES = {".md", ".py"}


def clean(text: str) -> str:
    # 1. strip trailing spaces/tabs on every line, keep leading indentation
    lines = [line.rstrip() for line in text.splitlines()]
    text = "\n".join(lines)
    # 2. squash 3+ newlines (2+ blank lines) into exactly one blank line
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip("\n") + "\n"


def load_docs(paths: list[str]) -> list[dict]:
    # step 1: collect every candidate file, in a fixed order
    files = []
    for p in paths:
        p = Path(p)
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            files.extend(sorted(p.rglob("*")))
        else:
            print(f"Warning: {p} not found, skipping.")

    # step 2: filter, read, clean, keep
    docs = []
    for f in files:
        if not f.is_file():
            continue
        if f.name in SKIP_NAMES or f.suffix not in KEEP_SUFFIXES:
            continue
        if any(part in SKIP_DIRS for part in f.parts):
            continue

        text = clean(f.read_text(encoding="utf-8"))
        if not text.strip():
            continue

        docs.append({"source": f.as_posix(), "text": text})
    return docs


def fixed_chunks(text: str, size: int, overlap: int) -> list[str]:
    """Split text into fixed-size chunks with overlap."""
    if size <= 0:
        raise ValueError("size must be positive")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must be >= 0 and smaller than size")
    if not text:
        return []

    chunks = []
    step = size - overlap
    start = 0
    while True:
        chunks.append(text[start:start + size])
        if start + size >= len(text):
            break
        start += step
    return chunks


if __name__ == "__main__":
    # quick test of clean()
    # sample = "hello   \n\n\n\n\nworld\t\n    indented line  "
    # print(fixed_chunks(clean(sample), 15, 3))
    # print(fixed_chunks("abcdefghij", 4, 1))   # the last-chunk trap
    # print(fixed_chunks("abc", 4, 1))          # text shorter than size
    # print(fixed_chunks("", 4, 1))             # empty text
    # print(fixed_chunks("abcdefghij", 4, 4))   # should raise ValueError, not hang
    # print(fixed_chunks("abcdefghij", 4, -2))  # ['abcd', 'ghij']: 'e' and 'f' are lost

    for size, overlap in [(4, 4), (4, -2), (0, 0)]:
        try:
            fixed_chunks("abcdefghij", size, overlap)
            print(size, overlap, "→ no error ❌")
        except ValueError as e:
            print(size, overlap, "→ ValueError ✅", e)
    # expected: 'hello\n\nworld\n    indented line\n'

    # docs = load_docs(["stages", "day15", "day16"])
    # print(len(docs), "docs")
    # for d in docs:
    #     print(f"{len(d['text']):>7} chars  {d['source']}")

    # assert not any(d["source"].endswith(".env") for d in docs), ".env leaked!"