# Architecture

The model is a decoder-only Transformer (GPT) over characters. The diagram below shows the training data flow, the model, the loss and the text-generation loop. Sizes shown in the preset box are for the `small` preset in `day1-14/06_gpt.py`.

```mermaid
flowchart TD
    subgraph Data[Data and Training]
        TEXT[input.txt] --> CHARS[Character vocabulary]
        CHARS --> ENC[Encode characters to token IDs]
        ENC --> SPLIT[90% train / 10% validation]
        SPLIT --> BATCH[Random batches: x, y]
        BATCH --> IDX[Token IDs x shape B, T]
    end

    subgraph GPT[GPT Model]
        IDX --> TOK[Token embedding]
        TOK --> ADD[Add embeddings]
        POS[Positional embedding<br/>T positions] --> ADD

        ADD --> LN1A[Block 1..n_layer]
        LN1A --> B2[LayerNorm 1]
        B2 --> MHAQ

        subgraph MHA[Multi-head causal self-attention]
            MHAQ[K, Q, V projections]
            MHAQ --> SCALE[Scaled dot-product QK^T / sqrt head_size]
            SCALE --> MASK[Causal lower-triangle mask]
            MASK --> SOFT[Softmax]
            SOFT --> WD[Attention dropout]
            WD --> VO[Weighted value vectors]
            VO --> CAT[Concatenate heads]
            CAT --> OPROJ[Output projection + dropout]
        end

        LN1A --> ARES[Residual add]
        OPROJ --> ARES
        ARES --> LN2A[LayerNorm 2]
        LN2A --> F1

        subgraph FFN[Feed-forward network]
            F1[Linear n_embd -> 4n_embd]
            F1 --> RELU[ReLU]
            RELU --> F2[Linear 4n_embd -> n_embd]
            F2 --> FDR[Dropout]
        end

        FDR --> FRES[Residual add]
        ARES --> FRES
        FRES --> NEXT{Next Transformer block?}
        NEXT -- Yes --> LN1A
        NEXT -- No --> LNFINAL[Final LayerNorm]
        LNFINAL --> LMHEAD[Linear n_embd -> vocab_size]
        LMHEAD --> LOGITS[Logits shape B, T, vocab_size]
    end

    LOGITS --> CE[Cross-entropy loss]
    BATCH -- targets y --> CE
    CE --> OPT[AdamW + backpropagation]
    OPT --> UPD[Update model parameters]

    LOGITS --> SAMPLE[Take logits at last position]
    SAMPLE --> SOFTGEN[Softmax over vocabulary]
    SOFTGEN --> MULTI[Multinomial sampling]
    MULTI --> NEXTTOK[Append sampled token]
    NEXTTOK --> CROP[Keep last block_size tokens]
    CROP --> IDX

    subgraph Shapes[Default small preset]
        CFG[batch_size=32<br/>block_size=32<br/>n_embd=64<br/>n_head=4<br/>n_layer=4<br/>head_size=16]
    end
```

## Notes

- **Residual paths:** each block adds the attention output and the feed-forward output back to its input, so shapes stay `[B, T, n_embd]` throughout.
- **LayerNorm is applied before** attention and before the feed-forward layer (pre-norm), plus one final LayerNorm before the output layer.
- **Generation** crops the running text to the last `block_size` tokens, because the position embedding table has exactly `block_size` rows.
- **Loss** compares the logits at every position with the target `y`, which is the input shifted by one character.