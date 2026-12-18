import re
import json
from answer import answer
RUNS = 5
REFUSAL = "not in sources."


def check(text, n_sources, should_answer, must_include=()):
    clean = text.strip().lower().replace("\u2019", "'")          # curly ' → straight '
    cites = [int(n) for n in re.findall(r"\[(\d+)\]", text)]
    refused = clean.startswith(REFUSAL)

    return {
        "citations_valid": all(1 <= c <= n_sources for c in cites),
        "cited_something": refused or len(cites) > 0,
        "right_behaviour": refused != should_answer,      # refuse only when it should
        "keywords_found": all(w.lower() in clean for w in must_include),
    }


if __name__ == "__main__":
    tests = [
        {"q": "Why was my git push rejected, and what should I do?",
         "should_answer": True, "must_include": ["pull"]},
        {"q": "What happens if I give my GPT one more token than it was built for?",
         "should_answer": False, "must_include": []},
    ]

    passed = 0

    with open("day18/check_log.jsonl", "w") as log:
        for t in tests:
            passes = 0
            for run in range(RUNS):
                text, results, stop = answer(t["q"])
                r = check(text, len(results), t["should_answer"], t["must_include"])
                ok = all(r.values()) and stop == "end_turn"
                passes += ok
                log.write(json.dumps({"q": t["q"], "run": run, "ok": ok,
                                    "checks": r, "stop": stop, "answer": text}) + "\n")
                if not ok:
                    print("  FAIL ANSWER:", text[:200])
            print(f"{passes}/{RUNS}  {t['q'][:55]}")