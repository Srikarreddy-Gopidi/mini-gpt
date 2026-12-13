# mini-gpt

A character-level GPT built from scratch in PyTorch, following Andrej Karpathy's ["Let's build GPT: from scratch, in code, spelled out"](https://youtu.be/kCc8FmEb1nY). The code is my own restructured version, built one piece at a time so each addition can be run and measured.

Trained on Tiny Shakespeare. The final model has 10.8M parameters and reaches a validation loss of 1.48.

![Architecture](architecture.png)

See [ARCHITECTURE.md](./ARCHITECTURE.md) for the model and data-flow diagram.

## Stages

| Stage | File | What it adds | Val loss |
| --- | --- | --- | --- |
| 1 | `stages/01_data.py` | Text, character tokenizer, train/val split, batches | - |
| 2 | `stages/02_bigram.py` | Bigram baseline (lookup table) | about 2.5 |
| 3 | `stages/03_averaging.py` | Averaging past tokens with a lower-triangular matrix | - |
| 4 | `stages/04_self_attention.py` | One head of causal self-attention | 2.43 |
| 5a | `stages/05a_multihead.py` | Multi-head attention | 2.28 |
| 5b | `stages/05b_feedforward.py` | Feed-forward layer | 2.21 |
| 5c | `stages/05c_residual.py` | Residual connections | 2.19 |
| 5d | `stages/05d_layernorm.py` | Layer norm | 2.18 |
| 6 | `stages/06_gpt.py` | Stacked Transformer blocks, dropout, training, generation | 1.82 (small), 1.48 (big) |

Stages 1 to 5 use a context of 8 characters. Stage 6 has two presets, set by `PRESET` at the top of the file:

- `small`: 4 blocks, `n_embd=64`, context 32, about 210K parameters. Runs on a laptop in a few minutes.
- `big`: 6 blocks, `n_embd=384`, context 256, 10.8M parameters. Needs a GPU (Google Colab works).

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
curl -O https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```

Run any stage from the project root:

```bash
python stages/04_self_attention.py
python stages/06_gpt.py
```

Stage 6 saves its weights to `gpt_<preset>.pt` (not tracked by git). To generate text from saved weights without retraining:

```bash
python stages/generate.py 500
```

## Results

Big preset, 5000 steps: train loss 1.08, validation loss 1.48. Validation stopped improving around step 4000 while train loss kept falling, a sign of overfitting that more data or more dropout would address.

Sample from the trained model:

```
LUCIO:
Sir, well, what thou wilt be thyself?

DUKE VINCENTIO:
You know not, make all wailing;
```

The model learns speaker labels, line structure and many real words. It does not produce meaningful sentences, which is expected for a model this small.

## License

MIT. See [LICENSE](./LICENSE).

## Credits

Based on Andrej Karpathy's "Let's build GPT" lecture and the Tiny Shakespeare dataset from his [char-rnn](https://github.com/karpathy/char-rnn) repository.