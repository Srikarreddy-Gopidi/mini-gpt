# mini-gpt

A character-level GPT built from scratch in PyTorch, following Andrej Karpathy's ["Let's build GPT: from scratch, in code, spelled out"](https://youtu.be/kCc8FmEb1nY). The code is my own restructured version, built one piece at a time so each addition can be run and measured. After the build, I extended it with temperature, top-k and top-p sampling, measured their effect on the generated text, and compared the model and sampler against GPT-2. built a byte-level BPE tokenizer from scratch, and measured how the context window limits the model.

Trained on Tiny Shakespeare. The final model has 10.8M parameters and reaches a validation loss of 1.48.

![Architecture](architecture.png)

See [ARCHITECTURE.md](./ARCHITECTURE.md) for the model and data-flow diagram.

## Stages

| Stage | File | What it adds | Val loss |
| --- | --- | --- | --- |
| 1 | `stages/01_data.py` | Text, character tokenizer, train/val split, batches | - |
| 2 | `stages/02_bigram.py` | Bigram baseline (lookup table), with temperature sampling | about 2.5 |
| 3 | `stages/03_averaging.py` | Averaging past tokens with a lower-triangular matrix | - |
| 4 | `stages/04_self_attention.py` | One head of causal self-attention | 2.43 |
| 5a | `stages/05a_multihead.py` | Multi-head attention | 2.28 |
| 5b | `stages/05b_feedforward.py` | Feed-forward layer | 2.21 |
| 5c | `stages/05c_residual.py` | Residual connections | 2.19 |
| 5d | `stages/05d_layernorm.py` | Layer norm | 2.18 |
| 6 | `stages/06_gpt.py` | Stacked Transformer blocks, dropout, training, generation with temperature / top-k / top-p | 1.82 (small), 1.48 (big) |

Stages 1 to 5 use a context of 8 characters. Stage 6 has two presets, set by `PRESET` at the top of the file:

- `small`: 4 blocks, `n_embd=64`, context 32, about 210K parameters. Runs on a laptop in a few minutes.
- `big`: 6 blocks, `n_embd=384`, context 256, 10.8M parameters. Needs a GPU (Google Colab works).

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
curl -O https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
pip install transformers anthropic python-dotenv sentence-transformers scikit-learn matplotlib   # for day15/ and day16/  
```

Run any stage from the project root:

```bash
python stages/04_self_attention.py
python stages/06_gpt.py
```

Stage 6 saves its weights to `gpt_<preset>.pt` (not tracked by git). To generate text from saved weights without retraining:

To generate text from saved weights without retraining:

```bash
python stages/generate.py --n 500                          # plain sampling
python stages/generate.py --n 300 --temp 1.0 --top_p 0.9   # recommended
```

Options: `--n` (characters), `--temp` (temperature), `--top_k`, `--top_p`.
```

## Results

Big preset, 5000 steps: train loss 1.08, validation loss 1.48. Validation stopped improving around step 4000 while train loss kept falling, a sign of overfitting that more data or more dropout would address.

Sample from the trained model:

```
LUCIO:
Sir, well, what thou wilt be thyself?

DUKE VINCENTIO:
You know not, make all wailing;


The model learns speaker labels, line structure and many real words. It does not produce meaningful sentences, which is expected for a model this small.

## Sampling

`generate()` applies temperature, then top-k, then top-p, then samples. Made-up words in a ~300-character sample from the big model (one sample per setting):

| | temp 0.5 | temp 1.0 | temp 1.5 |
| --- | --- | --- | --- |
| plain | ~0 (repetitive) | ~5 | ~7 |
| top-k 5 | | ~2 | ~3 |
| top-p 0.9 | | **~1** | |

Top-p works better than a fixed top-k on characters: mid-word only one or two characters make sense, while at word boundaries many do, and top-p adapts to both.

## Comparison with GPT-2

`day15/hf_basics.py` loads GPT-2 small from Hugging Face (requires `pip install transformers`).

| | mini-gpt | GPT-2 small |
| --- | --- | --- |
| Parameters | 10.8M | 124.4M |
| Layers / heads / n_embd | 6 / 6 / 384 | 12 / 12 / 768 |
| Context | 256 | 1,024 |
| Tokenizer | 65 characters | 50,257 BPE tokens |

The blocks are the same design. GPT-2 differs in three ways: a fused QKV projection, GELU instead of ReLU, and weight tying between the embedding and output head. Running this repo's sampling loop on GPT-2's weights gives output identical to Hugging Face's `generate()`. Hugging Face is about 3.4× faster at 100 tokens because it uses a KV cache.

## BPE tokenizer

`day16/byte_pair_encoding.py` is a byte-level BPE tokenizer written from scratch: it trains on Tiny Shakespeare, then encodes and decodes any text.

Trained with 256 merges (vocabulary 512), it shrinks the text from 1,115,394 bytes to 568,210 tokens, **1.96× compression**, and decoding gives back the original exactly. The first merges are common English pairs (`'e '`, `'th'`, `'t '`); later ones are whole words from the plays (`'king'`, `'self'`).

| Tokenizer | Tokens for "KING RICHARD II: Thou art banish'd." | Vocabulary |
| --- | --- | --- |
| Characters (this model) | 35 | 65 |
| This BPE | 23 | 512 |
| GPT-2 | 12 | 50,257 |

Text it never saw, such as Hindi or emoji, falls back to raw bytes, so nothing is ever unknown; it just isn't compressed.

## Context window

`day16/context_window.py` tests the model's 256-token limit. At 257 tokens it fails: there is no row 256 in the position table (on the CPU this is an `IndexError`; on Apple's MPS the lookup went unchecked and the 256 × 256 attention mask caught it instead). That's why `generate()` crops its input to the last `block_size` tokens.

Doubling the window doubles the KV cache but quadruples the attention scores:

| Context | KV cache | Attention scores per layer |
| --- | --- | --- |
| 256 | 4.7 MB | 393K |
| 512 | 9.4 MB | 1.6M |
| 1,024 | 18.9 MB | 6.3M |
| 2,048 | 37.7 MB | 25.2M |

## Also in this repo

Follow-on exercises with open and hosted models:

- `day15/`: base vs instruct models and chat templates (Qwen2.5); calls to the Claude API (usage and cost, stateless multi-turn chat); prompt-engineering experiments (few-shot classification, JSON extraction, reasoning, prompt injection).
- `day16/semantic_search.py`: semantic search over 40 sentences with sentence embeddings (all-MiniLM-L6-v2). It finds answers that share no words with the question, but scores opposite sentences as nearly identical ("I love this phone" vs "I don't love this phone": 0.85).
- `day16/needle.py`: finding one or two hidden facts in ~24K tokens of Shakespeare with the Claude API.

## License

MIT. See [LICENSE](./LICENSE).

## Credits

Based on Andrej Karpathy's "Let's build GPT" lecture and the Tiny Shakespeare dataset from his [char-rnn](https://github.com/karpathy/char-rnn) repository.