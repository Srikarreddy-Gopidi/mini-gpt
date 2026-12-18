import json
from pathlib import Path
import time

import numpy as np
from sentence_transformers import SentenceTransformer

from load import load_docs
from structure import chunk_doc, embed_text

MODEL_NAME = "all-MiniLM-L6-v2"
MAX_SIZE = 500
FOLDERS = ["day1-14", "day15", "day16"]
OUT = Path("day17/index")


if __name__ == "__main__":
    # 1. records (same as tokens.py)
    docs = load_docs(FOLDERS)
    chunks = [r for d in docs for r in chunk_doc(d, MAX_SIZE)]
    print("chunks:", len(chunks))

    # remove exact duplicate texts: keep the first, remember the other files
    seen = {}        # text → the record we kept
    unique = []
    for c in chunks:
        t = c["text"]
        if t in seen:
            seen[t]["also_in"].append(c["source"])   # note the copy, don't keep it
        else:
            c["also_in"] = []
            seen[t] = c
            unique.append(c)
    print(f"removed {len(chunks) - len(unique)} duplicate chunks")
    chunks = unique
    print("chunks after dedup:", len(chunks))

    # 2. what the model reads: heading + text
    texts = [embed_text(c) for c in chunks]

    # 3. encode in batches of 64, each vector scaled to length 1
    model = SentenceTransformer(MODEL_NAME)
    t0 = time.time()
    emb = model.encode(texts, batch_size=64, normalize_embeddings=True,
                       convert_to_numpy=True)
    print(f"encoded in {time.time() - t0:.1f}s")

    # 4. look at what came out
    print("shape:", emb.shape, emb.dtype)
    print("first 5 numbers of row 0:", emb[0, :5].round(3))
    norms = np.linalg.norm(emb.astype(np.float64), axis=1)
    print("lengths: min", norms.min().round(4), " max", norms.max().round(4))

    # 5. save: vectors, records, and what made them
    assert emb.shape[0] == len(chunks), "vectors and chunks are out of step!"
    OUT.mkdir(parents=True, exist_ok=True)

    np.save(OUT / "embeddings.npy", emb)

    with open(OUT / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    meta = {"model": MODEL_NAME, "max_size": MAX_SIZE, "folders": FOLDERS,
            "count": len(chunks), "dim": int(emb.shape[1])}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("saved to", OUT)