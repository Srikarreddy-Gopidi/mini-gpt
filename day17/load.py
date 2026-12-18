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




if __name__ == "__main__":
    # quick test of clean()
    # sample = "hello   \n\n\n\n\nworld\t\n    indented line  "
    # print(fixed_chunks(clean(sample), 15, 3))
    

    docs = load_docs(["day1-14", "day15", "day16"])
    print(len(docs), "docs")
    for d in docs:
        print(f"{len(d['text']):>7} chars  {d['source']}")

    assert not any(d["source"].endswith(".env") for d in docs), ".env leaked!"