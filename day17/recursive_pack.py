from fixed_chunks import fixed_chunks
import random
from load import load_docs

def pack(pieces: list[str], max_size: int, sep: str) -> list[str]:
    """Join pieces with sep, starting a new chunk whenever the next piece
    would push the current chunk over max_size."""
    chunks = []
    current = ""
    for piece in pieces:
        # what current would be if we added this piece
        # (no sep before the very first piece)
        candidate = current + sep + piece if current else piece

        if len(candidate) <= max_size:
            current = candidate          # it fits: keep growing
        else:
            if current:                  # it doesn't fit: close the current chunk
                chunks.append(current)
            current = piece              # and start a new one with this piece

    if current:                          # don't lose the last chunk
        chunks.append(current)
    return chunks

SEPARATORS = ["\n\n", "\n", ". ", " "]

def recursive_chunks(text: str, max_size: int, separators=SEPARATORS) -> list[str]:
    # 1. already small enough → done
    if len(text) <= max_size:
        return [text] if text.strip() else []

    # 2. no separators left → fall back to a hard cut
    if not separators:
        return fixed_chunks(text, max_size, 0)

    sep, rest = separators[0], separators[1:]
    pieces = text.split(sep)

    # 3. any piece still too big → split THAT piece with the next separator
    small_pieces = []
    for piece in pieces:
        if len(piece) <= max_size:
            small_pieces.append(piece)
        else:
            small_pieces.extend(recursive_chunks(piece, max_size, rest))

    # 4. glue the small pieces back into boxes
    return pack(small_pieces, max_size, sep)


if __name__ == "__main__":
    docs = load_docs(["day1-14", "day15", "day16"])
    MAX = 500
    all_chunks = []
    for d in docs:
        pieces = recursive_chunks(d["text"], MAX)
        for i, t in enumerate(pieces):
            all_chunks.append({"source": d["source"], "chunk_index": i, "text": t})
        print(f"{len(pieces):>4} chunks  {d['source']}")

    print("\nTotal chunks:", len(all_chunks))
    sizes = [len(c["text"]) for c in all_chunks]
    print("smallest:", min(sizes), " largest:", max(sizes),
          " average:", sum(sizes) // len(sizes))

    random.seed(0)
    for c in random.sample(all_chunks, 3):
        print("\n---", c["source"], "chunk", c["chunk_index"], "---")
        print(repr(c["text"]))


    # quick test of recursive_chunks()
    # text = "aaa\n\nbbb ccc ddd eee\n\nff"
    # print(recursive_chunks(text, max_size=8))