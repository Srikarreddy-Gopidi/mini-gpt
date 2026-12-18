import json
from collections import Counter
from pathlib import Path

import numpy as np

OUT = Path("day17/index")

# 1. load the three files back from disk
emb = np.load(OUT / "embeddings.npy")
with open(OUT / "chunks.jsonl", encoding="utf-8") as f:
    chunks = [json.loads(line) for line in f]
meta = json.loads((OUT / "meta.json").read_text(encoding="utf-8"))

assert emb.shape[0] == len(chunks) == meta["count"], "index files don't match!"
print("meta:", meta)
print("loaded:", emb.shape, "and", len(chunks), "records")
print(f"embeddings.npy: {(OUT / 'embeddings.npy').stat().st_size / 1024:.0f} KB")

# 2. exact duplicate texts
counts = Counter(c["text"] for c in chunks)
dups = {t: n for t, n in counts.items() if n > 1}
print(f"\nduplicate texts: {len(dups)} distinct, "
      f"{sum(dups.values()) - len(dups)} extra copies")
for t, n in sorted(dups.items(), key=lambda x: -x[1])[:5]:
    where = [c["id"] for c in chunks if c["text"] == t]
    print(f"\n  x{n}: {t[:60]!r}")
    print("     ", where)

# 3. where the removed copies came from
with_copies = [c for c in chunks if c.get("also_in")]
print(f"\nrecords with copies elsewhere: {len(with_copies)}")
for c in with_copies[:5]:
    print(f"  {c['id']:<34} also_in: {c['also_in']}")