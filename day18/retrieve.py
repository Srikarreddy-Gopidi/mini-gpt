import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

# day17/index, found from this file's location, so it works from any folder
INDEX_DIR = Path(__file__).resolve().parent.parent / "day17" / "index"

embeddings = np.load(INDEX_DIR / "embeddings.npy")

with open(INDEX_DIR / "chunks.jsonl") as f:
    records = [json.loads(line) for line in f]

with open(INDEX_DIR / "meta.json") as f:
    meta = json.load(f)

# the label check: all three files must agree
assert len(embeddings) == len(records) == meta["count"], "index files don't match, rerun embed.py"

model = SentenceTransformer(meta["model"])   # name read from the label, never typed

def retrieve(question, k=5):
    # 1. question → numbers (same normalize setting as embed.py)
    q_vec = model.encode(question, normalize_embeddings=True)

    # 2. score against every chunk with one multiply → shape (209,)
    scores = np.dot(embeddings, q_vec)

    # 3. top k, highest first → list of (score, record)
    top_indices = np.argsort(scores)[::-1][:k]
    top = [(scores[i], records[i]) for i in top_indices]
    return top

if __name__ == "__main__":

    question = "What happens if I give my GPT one more token than it was built for?"
    # for rank, (score, rec) in enumerate(retrieve(question, k=10), start=1):
    #     preview = rec["text"][:70].replace("\n", " ")
    #     print(f"{rank:2}. {score:.3f}  {rec['source']}")
    #     print(f"     heading: ...{rec['heading'][-45:]}")
    #     print(f"     text:    {preview}")

    # where did the chunk that mentions "257" end up?
    q_vec = model.encode(question, normalize_embeddings=True)
    scores = embeddings @ q_vec
    assert not np.isnan(scores).any(), "NaN in scores"
    order = np.argsort(scores)[::-1]          # all 209 positions, best first
    for rank, i in enumerate(order, start=1):
        if "257" in records[i]["text"]:
            print(f"\n'257' chunk: rank {rank}, score {scores[i]:.3f}")
            print(f"  heading: ...{records[i]['heading'][-45:]}")
    # print("model:", meta["model"])
    # print("embeddings:", embeddings.shape)
    # print("records:", len(records))
    # print("first record keys:", list(records[0].keys()))