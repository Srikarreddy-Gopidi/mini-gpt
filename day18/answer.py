import anthropic
from dotenv import load_dotenv

from retrieve import retrieve
from prompt import SYSTEM, build_prompt

load_dotenv()                      # reads ANTHROPIC_API_KEY from .env
client = anthropic.Anthropic()
MODEL = "claude-haiku-5-5"


def answer(question, k=5):
    results = retrieve(question, k=k)
    user_msg = build_prompt(question, results)

    response = client.messages.create(
        model=MODEL,
        max_tokens=1000,           # room for thinking + answer (Day 16: 200 was too small)
        system=SYSTEM,
        messages=[{"role": "user", "content": user_msg}],
    )

    # read by type: a thinking block may come first (Day 15 lesson)
    text = "".join(b.text for b in response.content if b.type == "text")
    return text, results, response.stop_reason


if __name__ == "__main__":
    question = "Why was my git push rejected, and what should I do?"
    text, results, stop = answer(question)

    print("stop_reason:", stop)
    print("\nANSWER:\n", text)
    print("\nSOURCES GIVEN:")
    for n, (score, rec) in enumerate(results, start=1):
        print(f"  [{n}] {score:.3f}  {rec['source']}")