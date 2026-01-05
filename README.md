# NanoChat: Understanding GPT from Scratch

I've been diving deep into how GPT actually works under the hood. This repo contains my implementation based on Karpathy's nanoGPT, but more importantly, this README is my attempt to document what I learned about the internals of a transformer language model.

## The Building Blocks

### Token Embeddings: It's Just a Lookup Table

One thing that confused me initially was the token embedding layer. Is it a neural network layer? A projection? Turns out, it's neither — it's just a lookup table.

```python
self.token_embedding_table = nn.Embedding(vocab_size, n_embd)  # (65, 384)
```

When you pass token indices like `[5, 12, 3]`, it simply retrieves rows 5, 12, and 3 from a learnable matrix. No matrix multiplication happens here — just indexing. This is way more efficient than multiplying one-hot vectors by a weight matrix, even though mathematically they're equivalent.

### Position Embeddings: Also a Lookup Table

Same deal with positions:

```python
self.position_embedding_table = nn.Embedding(block_size, n_embd)  # (256, 384)
```

Each position (0 to 255) gets its own learned vector. During forward pass, we just look up positions `[0, 1, 2, ..., T-1]` and add them to the token embeddings. This gives the model information about both *what* each token is and *where* it appears.

### Projection Layers: This is Where Matrix Multiplication Happens

Unlike embeddings, `nn.Linear` layers are actual matrix multiplications:

```python
self.query = nn.Linear(n_embd, head_size, bias=False)  # 384 → 64
```

This is where the "neurons" live. The operation is `y = xW + b`, projecting vectors from one dimensional space to another. In attention, we use these to project our embeddings into Query, Key, and Value spaces.

## Multi-Head Attention: The Core of the Transformer

### Single Head Mechanics

Each attention head takes input of shape `(B, T, 384)` and projects it down:

```
x (B, T, 384) → Q (B, T, 64)  via W_query (384, 64)
x (B, T, 384) → K (B, T, 64)  via W_key (384, 64)
x (B, T, 384) → V (B, T, 64)  via W_value (384, 64)
```

The same weight matrices are applied to every sample in the batch — this is fundamental to how neural networks generalize.

### Concatenating Multiple Heads

This is where I kept getting confused, so let me spell it out clearly. With 6 heads, each outputting `(B, 256, 64)`:

```
Head 1: (B, 256, 64)  ─┐
Head 2: (B, 256, 64)  ─┤
Head 3: (B, 256, 64)  ─┼──► concat along dim=-1 ──► (B, 256, 384)
Head 4: (B, 256, 64)  ─┤
Head 5: (B, 256, 64)  ─┤
Head 6: (B, 256, 64)  ─┘
```

For a single token position, after concatenation:
```
[head1_features | head2_features | head3_features | head4_features | head5_features | head6_features]
      64              64              64               64               64               64
```

### The Output Projection

After concatenation, we apply another projection:

```python
self.proj = nn.Linear(384, 384)
```

This mixes information from all heads together. Before projection, the head outputs are just stacked side by side. After projection, each output value is influenced by ALL heads. This is how the model learns to combine different attention patterns.

## The Transformer Block

Each block follows this pattern (Pre-LN architecture):

```python
x = x + self.sa(self.ln1(x))    # LayerNorm BEFORE attention, then residual
x = x + self.ffwd(self.ln2(x))  # LayerNorm BEFORE FFN, then residual
```

Important: LayerNorm comes BEFORE the sub-layer, not after. This is called Pre-LN and helps with training stability.

### Feed Forward Network

The FFN expands and contracts:

```
(B, 256, 384) → Linear → (B, 256, 1536)  # expand 4x
             → ReLU
             → Linear → (B, 256, 384)    # contract back
```

This is where the model does "thinking" — the attention gathers information, and the FFN processes it.

## Training: How It All Comes Together

### Batch Construction

```python
x = data[i:i+block_size]      # (64, 256) - input sequences
y = data[i+1:i+block_size+1]  # (64, 256) - targets (shifted by 1)
```

### Causal Masking Creates Multiple Training Targets

This is clever. Due to the causal mask (lower triangular), each position can only see previous positions:

```
Position 0: sees [tok0]              → predicts tok1
Position 1: sees [tok0, tok1]        → predicts tok2
Position 2: sees [tok0, tok1, tok2]  → predicts tok3
...
Position 255: sees [tok0...tok255]   → predicts tok256
```

So one sequence of 256 tokens gives us 256 training targets! With batch size 64:

```
64 sequences × 256 targets = 16,384 predictions per batch
```

The loss is computed over all 16,384 predictions:

```python
logits = logits.view(B*T, C)    # (16384, 65)
targets = targets.view(B*T)     # (16384,)
loss = F.cross_entropy(logits, targets)
```

### Weight Sharing Across Batches

Every operation uses the same weights for all samples in the batch. The batch dimension is just for parallel processing — the model learns ONE set of weights that works for ANY input. This is why neural networks can generalize.

## Inference: Generating Text

Here's how generation works:

1. **Crop to context window**: If sequence > 256 tokens, take the last 256
2. **Forward pass**: Get logits of shape `(1, T, 65)`
3. **Take last position**: We only care about position `[-1]` — what comes next
4. **Sample**: Use `torch.multinomial` to sample from the probability distribution (NOT argmax!)
5. **Append and repeat**: Add the new token to the sequence, go to step 1

```python
def generate(self, idx, max_new_tokens):
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -block_size:]           # crop to last 256
        logits, _ = self(idx_cond)                # forward pass
        logits = logits[:, -1, :]                 # last position only
        probs = F.softmax(logits, dim=-1)         # get probabilities
        idx_next = torch.multinomial(probs, 1)    # SAMPLE, not argmax
        idx = torch.cat([idx, idx_next], dim=1)   # append
    return idx
```

The sampling (vs taking argmax) is crucial — it introduces randomness and creativity. If you always took the highest probability token, generation would be deterministic and repetitive.

## Full Forward Pass Visualization

```
Input: (1, 256) integer indices
         ↓
Token Embedding Lookup: (1, 256, 384)
         +
Position Embedding Lookup: (1, 256, 384)
         ↓
┌────────────────────────────────────┐
│           Block × 6                │
│  ┌──────────────────────────────┐  │
│  │ x + MultiHeadAttn(LayerNorm(x)) │
│  │ x + FFN(LayerNorm(x))           │
│  └──────────────────────────────┘  │
└────────────────────────────────────┘
         ↓
Final LayerNorm: (1, 256, 384)
         ↓
LM Head Projection: (1, 256, 65)
         ↓
Softmax + Sample from last position
         ↓
Next Token
```

## Model Size

```
vocab_size = 65 (characters)
n_embd = 384
n_head = 6
n_layer = 6
block_size = 256

Total: ~10.8M parameters
```

## What I Learned

1. **Embeddings are lookup tables**, not neural network layers
2. **Projection layers (nn.Linear) are where matrix multiplication happens**
3. **Same weights are shared across all batch samples** — this enables generalization
4. **Causal masking lets us get multiple training targets from one sequence**
5. **Generation uses sampling, not argmax** — randomness enables creativity
6. **Pre-LN architecture**: LayerNorm comes BEFORE attention/FFN, not after

---

*Built while learning from Andrej Karpathy's "Let's build GPT" video series.*
