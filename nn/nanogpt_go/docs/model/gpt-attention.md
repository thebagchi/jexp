# Causal Self-Attention

Causal self-attention is the step in each block where the tokens exchange information.
Each token makes a weighted mean of the values of the tokens up to it.
The token itself sets the weights: the token compares its query with the key of each earlier token.
A token never takes information from a token after it (see [what causal means](gpt-forward.md#what-causal-means)).

![The attention of one head with numbers: Q times K transposed gives the scores, the causal mask hides the later tokens, the softmax of each row gives the weights, and the weights times V give the output](../img/gpt-attention.svg)

## Symbols

| Symbol | Meaning |
|---|---|
| B, T, C, H | The same as in the [forward pass](gpt-forward.md). |
| d | The numbers of each head: d = C / H. GPT-2 124M: C = 768, H = 12, d = 64. |
| q, k, v | The query, the key and the value of a token: d numbers each, in one head. |
| Q, K, V | The q, k and v of all T tokens of one row: T × d each. |
| S | The scores: S = Q × Kᵀ × 1/√d, T × T. Row i has the scores of token i. |
| P | The weights: the softmax of each row of S, T × T. Each row adds up to 1. |
| out | The output of the head: out = P × V, T × d. |

## Steps of one head, with numbers

The picture uses 4 tokens (The, cat, sat, on) and d = 2.
The orange row follows the token "sat".

1. Scores: multiply the query of each token with the key of each token, and divide by √d.
   For "sat", q = (1, 1). The keys of The, cat and sat give the scores 0.71, 1.41 and 0.71.
   A large score means that the key matches the query well.
2. Causal mask: the score of each later token becomes −∞. For "sat", the token "on" is later.
3. Softmax of each row: the weights are e^score / (the sum of e^score in the row).
   For "sat", the weights are 0.25, 0.50 and 0.25. The weight of "on" is e^−∞ = 0.
4. Output: the weighted sum of the values. For "sat":
   out = 0.25 · (1, 0) + 0.50 · (0, 1) + 0.25 · (2, 1) = (0.75, 0.75).

Why divide by √d: a score is a sum of d products.
Without the factor, the scores grow with d, and the softmax gives almost all of the weight to one token.

## Many heads

![Multi-head attention: the QKV projection gives q, k and v of C numbers each, each of the H heads takes its own d numbers, and the outputs of the heads join side by side before the output projection](../img/gpt-attention-heads.svg)

1. The QKV projection changes the C numbers of each token into 3 × C numbers: q, k and v.
2. Head h takes its own d numbers of q, k and v of each token, and does the steps above.
   Each head can look for a different thing: one head can follow the previous word, another head the subject of the sentence.
3. The outputs of the H heads join side by side: H × d = C numbers for each token.
4. The output projection (C to C) mixes the information of the heads.

The B × H heads do not depend on each other, so they can run at the same time.

## Only half of the work

The causal mask makes half of S unused.
Row i needs only the columns 0 to i.
Thus the products Q × Kᵀ and P × V do about half of the work of a full T × T square.

## Memory of the weights P

The backward pass needs P, so a forward pass before a backward pass keeps it.
P has B × H × T × T numbers in each block, 4 bytes each.

| B | T | H | P of one block | P of 12 blocks |
|---|---|---|---|---|
| 8 | 1024 | 12 | 403 MB | 4.8 GB |
| 4 | 1024 | 12 | 201 MB | 2.4 GB |
| 8 | 256 | 12 | 25 MB | 302 MB |

P grows with T × T. The other activations of a block grow with T only.
For each token, the other activations of a block have 16 × C numbers, and P has H × T numbers.
For GPT-2 124M at T = 1024, both are 12,288: P is as large as all of the other activations of the block together.
When there is no backward pass, one block's activations can be reused, P included.

One design keeps P. Another, Flash Attention, calculates the scores again in the backward pass, block by block, and does not keep the full square.

## Backward pass of one head

![The backward pass of one head: dout gives dP, the softmax backward gives dS, and from these the gradients of the values, the keys and the queries, with the numbers of the token sat](../img/gpt-attention-backward.svg)

The input is dout, the gradient of out (T × d).
The forward pass saved Q, K, V and P.

1. dP = dout × Vᵀ: the gradient of the weights.
2. Softmax backward: dS = P · (dP − m) · 1/√d, with m = the sum of P · dP over the row.
   dS is 0 after the token of the row, the same as P.
   The sum of each row of dS is 0, because the sum of the weights is always 1:
   if one weight goes up, other weights go down.
3. dV = Pᵀ × dout: each value gets the gradient of each token that used it, times its weight.
4. dK = dSᵀ × Q.
5. dQ = dS × K.

The numbers in the picture: for "sat" with dout = (1, 0), dP = 1.00, 0.00, 2.00 and m = 0.75.
Then dS = 0.04, −0.27, 0.22.
dS is the gradient of the loss for each score: a positive dS means that a higher score makes the loss larger.
The update moves each score in the opposite direction of its gradient.
Thus the update lowers the score of "sat" (dP = 2, above m) and raises the score of "cat" (dP = 0, below m).

dQ, dK and dV are the gradient of qkv (B × T × 3C).
The backward pass of the QKV projection then uses this gradient, as in [the rule of one linear layer](gpt-backward.md#the-rule-of-one-linear-layer).

The causal mask also saves work here.
Row i of P and of dS is 0 after token i, so later columns do not take part.

## See also

Attention is one part of a block in the [GPT-2 Forward Pass](gpt-forward.md).
The products of the queries and the keys are in [The Matrix Product](gemm.md).
The [GPT-2 Backward Pass](gpt-backward.md) uses the gradients of this page.
