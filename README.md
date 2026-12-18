# mini-gpt

A character-level GPT built from scratch in PyTorch, then used as a base for experiments with sampling, open and hosted LLMs, tokenizers, context windows, embeddings and retrieval-augmented generation (RAG).

The model follows Andrej Karpathy's ["Let's build GPT: from scratch, in code, spelled out"](https://youtu.be/kCc8FmEb1nY). The code is my own restructured version, built one piece at a time so each addition can be run and measured. It is trained on Tiny Shakespeare: the final model has **10.8M parameters** and reaches a **validation loss of 1.48**.

![Architecture](architecture.png)

See [ARCHITECTURE.md](./ARCHITECTURE.md) for the model and data-flow diagram.

## Contents

| Section | Folder | Topic |
| --- | --- | --- |
| [Building the model](#building-the-model) | `day1-14/` | The GPT, one idea per stage |
| [Setup](#setup) | | Install, train, generate |
| [Results](#results) | `day1-14/` | Loss and a sample |
| [Sampling](#sampling-temperature-top-k-top-p) | `day1-14/` | Temperature, top-k, top-p |
| [Open models and LLM APIs](#open-models-and-llm-apis-day15) | `day15/` | GPT-2, chat templates, Claude API, prompt engineering |
| [Tokens, context and embeddings](#tokens-context-and-embeddings-day16) | `day16/` | BPE tokenizer, context window, needle test, semantic search |
| [Retrieval-augmented generation](#retrieval-augmented-generation-day17-and-day18) | `day17/`, `day18/` | Index this repo, then answer questions about it with citations |
| [Repo layout](#repo-layout) | | Folders and what git ignores |

## Building the model

Each stage adds one idea and can be run on its own.

| Stage | File | What it adds | Val loss |
| --- | --- | --- | --- |
| 1 | `day1-14/01_data.py` | Text, character tokenizer, train/val split, batches | - |
| 2 | `day1-14/02_bigram.py` | Bigram baseline (lookup table), with temperature sampling | about 2.5 |
| 3 | `day1-14/03_averaging.py` | Averaging past tokens with a lower-triangular matrix | - |
| 4 | `day1-14/04_self_attention.py` | One head of causal self-attention | 2.43 |
| 5a | `day1-14/05a_multihead.py` | Multi-head attention | 2.28 |
| 5b | `day1-14/05b_feedforward.py` | Feed-forward layer | 2.21 |
| 5c | `day1-14/05c_residual.py` | Residual connections | 2.19 |
| 5d | `day1-14/05d_layernorm.py` | Layer norm | 2.18 |
| 6 | `day1-14/06_gpt.py` | Stacked Transformer blocks, dropout, training, generation with temperature / top-k / top-p | 1.82 (small), 1.48 (big) |
| - | `day1-14/generate.py` | Generate from saved weights without retraining | - |

Stages 1 to 5 use a context of 8 characters. Stage 6 has two presets, set by `PRESET` at the top of the file:

- **`small`**: 4 blocks, `n_embd=64`, context 32, about 210K parameters. Runs on a laptop in a few minutes.
- **`big`**: 6 blocks, `n_embd=384`, context 256, 10.8M parameters. Needs a GPU (Google Colab works).

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
curl -O https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```

The experiments in `day15/` to `day18/` need a few more packages:

```bash
pip install transformers anthropic python-dotenv sentence-transformers scikit-learn matplotlib
```

Scripts that call the Claude API read `ANTHROPIC_API_KEY` from a `.env` file in the project root (not tracked by git).

### Train and generate

Run any stage from the project root:

```bash
python day1-14/04_self_attention.py
python day1-14/06_gpt.py
```

Stage 6 saves its weights to `gpt_<preset>.pt` (not tracked by git). To generate text from saved weights without retraining:

```bash
python day1-14/generate.py --n 500                          # plain sampling
python day1-14/generate.py --n 300 --temp 1.0 --top_p 0.9   # recommended
```

Options: `--n` (characters), `--temp` (temperature), `--top_k`, `--top_p`.

## Results

Big preset, 5,000 steps: train loss 1.08, validation loss 1.48. Validation stopped improving around step 4,000 while train loss kept falling, a sign of overfitting that more data or more dropout would address.

Sample from the trained model:

```
LUCIO:
Sir, well, what thou wilt be thyself?

DUKE VINCENTIO:
You know not, make all wailing;
```

The model learns speaker labels, line structure and many real words. It does not produce meaningful sentences, which is expected for a model this small.

## Sampling: temperature, top-k, top-p

`generate()` applies temperature, then top-k, then top-p, then samples. Made-up words in a ~300-character sample from the big model (fixed seed, one sample per setting):

| | temp 0.5 | temp 1.0 | temp 1.5 |
| --- | --- | --- | --- |
| plain | ~0 (repetitive) | ~5 | ~7 |
| top-k 5 | | ~2 | ~3 |
| top-p 0.9 | | **~1** | |

Top-p works better than a fixed top-k on characters: mid-word only one or two characters make sense, while at word boundaries many do, and top-p adapts to both. No setting rescues a temperature that is too high.

## Open models and LLM APIs (`day15/`)

| File | What it does |
| --- | --- |
| `hf_basics.py` | Load GPT-2 small from Hugging Face, map it layer by layer to this model, count its parameters, and run this repo's sampling loop on its weights |
| `chat_template.py` | Base vs instruct model (Qwen2.5) with and without its chat template |
| `api_basics.py` | First calls to the Claude API: reading the reply, token usage and cost |
| `api_chats.py` | Multi-turn chat with a stateless API: the whole history is resent each call |
| `prompt_eval.py` | Sentiment classification with a vague prompt, clear rules, then few-shot examples |
| `extract_json.py` | JSON extraction with a casual prompt vs a strict schema |
| `reasoning.py` | Reasoning tasks on Claude Haiku, answered directly or with thinking |
| `reasoning_local.py` | The same tasks on a small local model (Qwen 0.5B), with and without step-by-step prompting |
| `prompt_injection.py` | Four injection attacks hidden in the input text |

### Comparison with GPT-2

| | mini-gpt | GPT-2 small |
| --- | --- | --- |
| Parameters | 10.8M | 124.4M |
| Layers / heads / n_embd | 6 / 6 / 384 | 12 / 12 / 768 |
| Context | 256 | 1,024 |
| Tokenizer | 65 characters | 50,257 BPE tokens |

The blocks are the same design. GPT-2 differs in three ways: a fused QKV projection, GELU instead of ReLU, and weight tying between the embedding and the output head. Its parameter count (124,439,808) checks out by hand. Running this repo's sampling loop on GPT-2's weights gives output identical to Hugging Face's `generate()`, which is about 3.4× faster at 100 tokens because it uses a KV cache.

### Results

| Experiment | Result |
| --- | --- |
| Base vs instruct | Only the instruct model with its chat template followed "answer in exactly 2 sentences" |
| Stateless chat | Input grew from 44 to 172 tokens over a few turns, because every call resends the history |
| Sentiment classification | Vague prompt 0/12 → clear rules 11/12 → few-shot 12/12 |
| JSON extraction | Casual prompt 0/5 parsed → strict schema 5/5 (20/20 on a second set) |
| Reasoning, Claude Haiku | 8/8, using thinking only where it was needed |
| Reasoning, Qwen 0.5B | 2/8 either way: step-by-step fixed some tasks and broke others |
| Prompt injection | Resisted all 4 attacks, but still repeated a spam URL from the input |

## Tokens, context and embeddings (`day16/`)

| File | What it does |
| --- | --- |
| `byte_pair_encoding.py` | A byte-level BPE tokenizer written from scratch: train, encode, decode |
| `context_window.py` | What happens past the 256-token window, and how memory grows with context length |
| `needle.py` | Hide one or two facts in ~24K tokens of Shakespeare and ask Claude Haiku to find them |
| `semantic_search.py` | Search 40 sentences by meaning with sentence embeddings, and plot them on a map |

### BPE tokenizer

Trained on Tiny Shakespeare with 256 merges (vocabulary 512), it shrinks the text from 1,115,394 bytes to 568,210 tokens, **1.96× compression**, and decoding gives back the original exactly. The first merges are common English pairs (`'e '`, `'th'`, `'t '`); later ones are whole words from the plays (`'king'`, `'self'`).

| Tokenizer | Tokens for "KING RICHARD II: Thou art banish'd." | Vocabulary |
| --- | --- | --- |
| Characters (this model) | 35 | 65 |
| This BPE | 23 | 512 |
| GPT-2 | 12 | 50,257 |

Text it never saw, such as Hindi or emoji, falls back to raw bytes, so nothing is ever unknown; it just isn't compressed.

### Context window

At 257 tokens the model fails: there is no row 256 in the position table (on the CPU this is an `IndexError`; on Apple's MPS the lookup went unchecked and the 256 × 256 attention mask caught it instead). That's why `generate()` crops its input to the last `block_size` tokens.

Doubling the window doubles the KV cache but quadruples the attention scores:

| Context | KV cache | Attention scores per layer |
| --- | --- | --- |
| 256 | 4.7 MB | 393K |
| 512 | 9.4 MB | 1.6M |
| 1,024 | 18.9 MB | 6.3M |
| 2,048 | 37.7 MB | 25.2M |

### Needle in a haystack

Claude Haiku found a single hidden fact at every position tested (0% to 100% of the way in) and a two-part fact 3/3 times. Five calls cost about $0.01.

### Semantic search

Sentences are embedded with all-MiniLM-L6-v2 (384 numbers each, length 1, so cosine similarity is a dot product).

- It finds answers that share no words with the question ("football game cancelled" → "match postponed", 0.53).
- It scores opposite sentences as nearly identical ("I love this phone" vs "I don't love this phone": 0.85), because averaging word vectors loses negation and word order.
- Scores are not probabilities, and there is no universal threshold.

![Embedding map](day16/embedding_map.png)

## Retrieval-augmented generation (`day17/` and `day18/`)

These answer questions about this repo using its own code and notes.

```
day17, once:          files → clean → chunk → embed → index on disk
day18, per question:  question → embed → score all chunks → top 5 → prompt → Claude Haiku → cited answer → checks
```

### Indexing (`day17/`)

| File | What it does |
| --- | --- |
| `load.py` | Load 24 files from `day1-14/`, `day15/` and `day16/`; skip `.git`, venvs and empty files; clean whitespace |
| `fixed_chunks.py` | Baseline: fixed-size chunks with overlap (cuts mid-word and mixes topics) |
| `recursive_pack.py` | Split on blank line → line → sentence → word, then pack pieces back up to 500 characters |
| `structure.py` | Split markdown by headings first, so no chunk crosses a heading; label code chunks with their file path |
| `tokens.py` | Check every chunk fits MiniLM's 256-token limit (largest: 224 to 255 tokens) |
| `embed.py` | Remove exact duplicate chunks (258 → 209), embed them, save `embeddings.npy`, `chunks.jsonl` and `meta.json` |
| `check_index.py` | Check that the three index files agree |
| `evaluate.py` | Hit@3 on 10 labelled questions in `eval_questions.json` |

| Run | Hit@3 | Change |
| --- | --- | --- |
| 1 | 6/10 | Headings added to markdown chunks |
| 2 | 8/10 | One wrong label fixed, file paths added to code chunks |

The index records which model made the vectors, and questions are always embedded with that same model. Changing the model or the chunking means running `embed.py` again.

### Answering (`day18/`)

| File | What it does |
| --- | --- |
| `retrieve.py` | Load the index once; `retrieve(question, k)` embeds the question, scores all 209 chunks with one matrix multiply, and returns the top k |
| `prompt.py` | Rules in the system prompt; each chunk in a numbered `<source>` tag; the question last |
| `answer.py` | Send the prompt to Claude Haiku and return the answer, the sources and the stop reason |
| `check.py` | Grade answers automatically, 5 runs per question, every answer logged |

The rules: use only the sources, cite every claim like `[1]`, and if the sources don't contain the answer, start the reply with `NOT IN SOURCES.` Text inside `<source>` tags is treated as material, never as instructions.

`check.py` checks four things for each answer: the citations point to real sources, it cites something (unless it refused), it refused only when it should have, and the expected key words are there.

| Question | Retrieval | Answer | Checks |
| --- | --- | --- | --- |
| "Why was my git push rejected, and what should I do?" | Right chunk 1st (0.68, next best 0.26) | Pull first, never force-push blindly, commit before pulling `[1]` | 5/5 |
| "What happens if I give my GPT one more token than it was built for?" | Right chunk 25th (0.23); the top 5 are related but don't hold the answer | `NOT IN SOURCES.`, then what the sources do show | 5/5 |

What I learned:

- **If retrieval misses, the model can't recover.** The 257 question and the notes mean the same thing but share almost no words, and the code chunk was cut just before the crash.
- **Bunched scores are a warning sign.** A hit had one clear winner; the miss had five scores within 0.07 of each other.
- **Sometimes the test is what's broken.** Two "failures" were correct refusals worded differently ("don't say" instead of "don't cover"). A fixed marker the model must start with fixed it, as a strict JSON schema did for extraction.
- **One run proves little.** The same test passed and failed with no code change, so each question runs 5 times and every answer is logged.

```bash
python day17/embed.py      # build the index (again after changing files or chunking)
python day18/answer.py     # ask a question
python day18/check.py      # run the tests (10 API calls, about 2 cents)
```

## Repo layout

| Folder | Contents |
| --- | --- |
| `day1-14/` | The model, built in 9 steps, plus `generate.py` |
| `day15/` | Hugging Face models, Claude API, prompt engineering |
| `day16/` | BPE tokenizer, context window, needle in a haystack, semantic search |
| `day17/` | RAG indexing: load, chunk, embed, evaluate |
| `day18/` | RAG answering: retrieve, prompt, answer, check |

Not tracked by git: `.env`, model weights (`*.pt`), the built index (`day17/index/`) and test logs (`day18/check_log.jsonl`).

## License

MIT. See [LICENSE](./LICENSE).

## Credits

Based on Andrej Karpathy's "Let's build GPT" lecture and the Tiny Shakespeare dataset from his [char-rnn](https://github.com/karpathy/char-rnn) repository.