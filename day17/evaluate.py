import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

OUT = Path("day17/index")
K = 3


def load_index():
    emb = np.load(OUT / "embeddings.npy")
    with open(OUT / "chunks.jsonl", encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]
    meta = json.loads((OUT / "meta.json").read_text(encoding="utf-8"))
    assert emb.shape[0] == len(chunks) == meta["count"], "index files don't match!"
    return emb, chunks, meta


def is_hit(chunk, item):
    """Correct if the chunk (or one of its removed copies) comes from an expected
    file, and, for markdown, sits under the expected heading."""
    files = [chunk["source"]] + chunk.get("also_in", [])
    if not any(f in item["sources"] for f in files):
        return False
    if chunk["source"].endswith(".md") and item["heading"]:
        return item["heading"] in chunk["heading"]
    return True


if __name__ == "__main__":
    emb, chunks, meta = load_index()
    model = SentenceTransformer(meta["model"])           # same model as the index
    questions = json.loads(Path("day17/eval_questions.json").read_text(encoding="utf-8"))

    q_emb = model.encode([item["q"] for item in questions], normalize_embeddings=True)
    scores = q_emb.astype(np.float64) @ emb.astype(np.float64).T   # (10, 209)

    hits = 0
    for qi, item in enumerate(questions):
        order = np.argsort(-scores[qi])          # chunk numbers, best first
        top = order[:K]
        hit = any(is_hit(chunks[i], item) for i in top)
        hits += hit

        # where did the first correct chunk land, if not in the top 3?
        rank = next((r + 1 for r, i in enumerate(order[:20]) if is_hit(chunks[i], item)), None)

        print(f"\n{'✓' if hit else '✗'} Q{qi + 1}: {item['q']}")
        for i in top:
            mark = "✓" if is_hit(chunks[i], item) else " "
            c = chunks[i]
            print(f"   {mark} {scores[qi, i]:.3f}  {c['id']:<34} {c['heading'][:40]}")
        if not hit:
            print(f"     first correct chunk at rank: {rank if rank else 'not in top 20'}")

    print(f"\nHit@{K}: {hits}/{len(questions)}")