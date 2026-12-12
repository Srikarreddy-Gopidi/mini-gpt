# mini-gpt

A character-level GPT built from scratch in PyTorch, following Andrej Karpathy's "Let's build GPT: from scratch, in code, spelled out".

The code grows in stages. Each stage is one file in `stages/`, and the final model is `gpt.py`.

| Stage | File | What it adds |
| --- | --- | --- |
| 1 | `stages/01_data.py` | Text, character tokenizer, train/val split, batches |
| 2 | `stages/02_bigram.py` | Bigram language model baseline |
| 3 | `stages/03_averaging.py` | Averaging past tokens with a lower-triangular matrix |
| 4 | `stages/04_self_attention.py` | One head of causal self-attention |
| 5 | `stages/05_block.py` | Multi-head attention, feed-forward, residuals, layer norm |
| 6 | `gpt.py` | Full model, training loop, text generation |

See [ARCHITECTURE.md](./ARCHITECTURE.md) for the model and data-flow diagram.

## Setup

```bash
pip install -r requirements.txt
wget https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
python stages/01_data.py
```

Train on a GPU (Google Colab works) for the later stages.
