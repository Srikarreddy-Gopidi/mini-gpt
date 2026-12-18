import re
from recursive_pack import recursive_chunks
from load import load_docs

HEADING = re.compile(r"^(#{1,6})\s+(.*)")   # 1–6 '#' then a space then the title


def split_sections(text: str) -> list[dict]:
    """Split markdown at heading lines. Each section gets its heading path."""
    sections = []
    stack = []          # [(level, title), ...], the headings we're currently "inside"
    body = []           # lines of the current section

    def close_section():
        content = "\n".join(body).strip()
        if content:     # skip sections with no text (e.g. a heading right before a sub-heading)
            path = " > ".join(title for level, title in stack if level > 1)   # skip the top-level heading
            sections.append({"heading": path, "text": content})

    for line in text.splitlines():
        m = HEADING.match(line)
        if m:
            close_section()             # finish the section we were in
            body = []
            level, title = len(m.group(1)), m.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()             # leave headings at the same or deeper level
            stack.append((level, title))
        else:
            body.append(line)
    close_section()                     # the last section
    return sections

def chunk_doc(doc: dict, max_size: int) -> list[dict]:
    """One loaded doc → list of chunk records with metadata."""
    if doc["source"].endswith(".md"):
        sections = split_sections(doc["text"])
    else:
        sections = [{"heading": "", "text": doc["text"]}]   # .py: one section, no heading

    records = []
    for sec in sections:
        for piece in recursive_chunks(sec["text"], max_size):
            i = len(records)
            records.append({
                "id": f"{doc['source']}#{i}",
                "source": doc["source"],
                "chunk_index": i,
                "heading": sec["heading"],
                "text": piece,
            })
    return records


def embed_text(c: dict) -> str:
    """Heading (or file path for code) + chunk text."""
    label = c["heading"] if c["heading"] else c["source"]
    return f"{label}\n{c['text']}"



if __name__ == "__main__":

    docs = load_docs(["day1-14", "day15", "day16"])
    all_chunks = [r for d in docs for r in chunk_doc(d, 500)]
    print("Total chunks:", len(all_chunks))

    notes = [c for c in all_chunks if c["source"].endswith(".md")]
    print("Progress-notes chunks:", len(notes))
    for c in notes[:8]:
        print(f"{c['id']:<32} | {c['heading'][:55]:<55} | {c['text'][:40]!r}")

    ## quick test of split_sections()
    # md = (
    #     "# Notes\nintro line\n\n"
    #     "## Day 15\n"
    #     "### Topic 4\nAPI stuff\n"
    #     "### Topic 5\nprompt stuff\n"
    #     "## Day 16\nbpe stuff\n"
    # )
    # for s in split_sections(md):
    #     print(repr(s["heading"]), "→", repr(s["text"]))