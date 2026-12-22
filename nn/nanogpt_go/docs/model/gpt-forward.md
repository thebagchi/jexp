# GPT-2 Forward Pass

The forward pass changes a batch of token ids into logits and a loss.
A GPT reads the tokens so far and gives a score to each possible next token.

![The GPT-2 forward pass: the main steps from left to right, and the inside of one block with the attention part, the MLP part and the two residual connections](../img/gpt-forward.svg)

## Symbols

| Symbol | Meaning |
|---|---|
| B | The number of rows in the batch. |
| T | The number of tokens in each row (the sequence length). |
| C | The width of the model. |
| V | The number of tokens in the vocabulary. |
| N | The number of blocks (layers). |
| H | The number of attention heads. |
| d | The width of one head: C / H. |
| x | The C numbers of each token. Each step changes x. |
| q | The query of a token: what the token looks for in the tokens before it. |
| k | The key of a token: what the token offers to the tokens after it. |
| v | The value of a token: what the token passes on when a query matches its key. |

The next picture shows each tensor to scale.
The height of a rectangle is T, and its width is the numbers of each token.
The copies behind a rectangle are the other rows of the batch.

![The tensor shapes of the forward pass: x is B × T × C, q, k and v are B × T × 3C, the attention weights are a causal T × T square for each head, the MLP is B × T × 4C and the logits are B × T × V](../img/gpt-forward-shapes.svg)

## Steps

1. The model reads B rows of T token ids.
2. For each token, the model adds two rows: the token embedding and the position embedding.
   The result x has C numbers for each token.
3. The model sends x through N blocks.
   Each block has two parts, and each part adds its result to x (the residual connection):
   1. Attention part: a layer normalization changes the C numbers of each token to a mean of 0 and a variance of 1.
      Then it multiplies each number by a learned scale and adds a learned shift.
      The query, key, value matrix makes three vectors for each token: q, k and v.
      Causal self-attention gives each token a weighted mean of the values of the tokens up to it.
      The weights are softmax(q · kᵀ / √d), separately for each of the H heads.
      A projection joins the heads, and the model adds the result to x.
   2. MLP part: a second layer normalization does the same to x.
      Expand makes each row 4 times wider (4C), the GELU activation changes each value, and project back makes the row C wide again.
      The model adds the result to x.
4. A final layer normalization does the same to x.
5. The output layer multiplies each row by the token embedding matrix. The two share the same weights.
   The result is the logits: V scores for each token, one score for each token of the vocabulary.
   A high score means that this token is a likely next token.
6. With targets, the cross-entropy loss compares the logits with the next tokens.
   The loss is the mean over all B × T positions.

## What causal means

The next picture follows one row of T = 5 tokens through the model.
Each token has its own column.
In each block, the attention lets a token take information from itself and from the tokens before it, and never from the tokens after it.
Thus the model can learn to predict the next token at each position at the same time: the token at position t sees only the positions up to t.

![One column for each token: in block 1, the token "on" takes information from "The", "cat", "sat" and itself; at the top, each column gives the most likely next token](../img/gpt-forward-tokens.svg)

## What the forward pass keeps

| Use | What the pass calculates | What it keeps |
|---|---|---|
| Training | The logits and the loss of all positions. | The activations of every block, for the backward pass. |
| Evaluation | The loss of all positions. | The activations of one block: the next block can write over them. |
| Writing text | The logits of the last position of each row. | The same small set as the evaluation. There are no targets. |

## See also

[Causal Self-Attention](gpt-attention.md) is the inside of one head.
[The Matrix Product](gemm.md) does the linear layers.
[The GPT-2 Backward Pass](gpt-backward.md) goes from the loss back to the weights.
[The Memory of the Model](memory.md) gives the bytes of these tensors.
