from load import load_docs
import random  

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
    docs = load_docs(["day1-14", "day15", "day16"])

    SIZE, OVERLAP = 500, 50
    all_chunks = []
    for d in docs:
        pieces = fixed_chunks(d["text"], SIZE, OVERLAP)
        for i, text in enumerate(pieces):
            all_chunks.append({"source": d["source"], "chunk_index": i, "text": text})
        print(f"{len(pieces):>4} chunks  {d['source']}")

    print("\nTotal docs:", len(docs))
    print("Total chunks:", len(all_chunks))

    # look at 3 real chunks, with the hidden characters visible
    random.seed(0)
    for c in random.sample(all_chunks, 3):
        print("\n---", c["source"], "chunk", c["chunk_index"], "---")
        print(repr(c["text"]))



# #sample examples for testing fixed_chunks

# print(fixed_chunks("abcdefghij", 4, 1))   # the last-chunk trap
# print(fixed_chunks("abc", 4, 1))          # text shorter than size
# print(fixed_chunks("", 4, 1))             # empty text
# print(fixed_chunks("abcdefghij", 4, 4))   # should raise ValueError, not hang
# print(fixed_chunks("abcdefghij", 4, -2))  # ['abcd', 'ghij']: 'e' and 'f' are lost

# for size, overlap in [(4, 4), (4, -2), (0, 0)]:
#     try:
#         fixed_chunks("abcdefghij", size, overlap)
#         print(size, overlap, "→ no error ❌")
#     except ValueError as e:
#         print(size, overlap, "→ ValueError ✅", e)
