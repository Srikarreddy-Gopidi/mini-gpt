from sentence_transformers import SentenceTransformer
from load import load_docs
from structure import chunk_doc, embed_text


model = SentenceTransformer("all-MiniLM-L6-v2")
tok = model.tokenizer
LIMIT = model.max_seq_length
print("model limit:", LIMIT, "tokens")



docs = load_docs(["day1-14", "day15", "day16"])
chunks = [r for d in docs for r in chunk_doc(d, 500)]

counts = [len(tok(embed_text(c))["input_ids"]) for c in chunks]

# simple text histogram, 32-token buckets
buckets = {}
for n in counts:
    b = (n // 32) * 32
    buckets[b] = buckets.get(b, 0) + 1
for b in sorted(buckets):
    print(f"{b:>4}-{b+31:<4} {'#' * buckets[b]} {buckets[b]}")

over = [(n, c["id"]) for n, c in zip(counts, chunks) if n > LIMIT]
print(f"\nchunks over {LIMIT}: {len(over)} of {len(chunks)}")
for n, cid in sorted(over, reverse=True)[:10]:
    print(f"  {n} tokens  {cid}")

chars = sum(len(embed_text(c)) for c in chunks)
print(f"\naverage chars per token: {chars / sum(counts):.2f}")