# GPT-2 Backward Pass

The backward pass calculates the gradient of the loss for each weight of the model.
The gradient of a weight tells how the loss changes when the weight changes.
AdamW then uses these gradients to change the weights.

The backward pass does the steps of the [forward pass](gpt-forward.md) again, in the opposite order.
Each backward step uses the values that its forward step saved (the activations).

![The GPT-2 backward pass: the forward steps in grey, the backward steps in red from right to left, and the inside of one block in the backward pass](../img/gpt-backward.svg)

## Symbols

| Symbol | Meaning |
|---|---|
| B, T, C, V, N | The same as in the [forward pass](gpt-forward.md). |
| dx | The gradient of x: how the loss changes when x changes. It has the same shape as x. |
| dW, db | The gradient of a weight matrix W and of a bias b. |
| p | The probabilities: the softmax of the logits. |
| onehot | 1 at the target token, 0 at the other tokens. |
| scale | 1 / (B · T · gradient accumulation steps). The loss is a mean, so each position gets this part. |

## Steps

1. Cross-entropy loss: the gradient of the logits is dlogits = scale · (p − onehot).
   With this gradient, the update lowers the score of each wrong token and raises the score of the target token.
2. Output layer: calculate dx for the input of the layer, and add dW to the gradient of the token embedding.
   The output layer and the token embedding use the same weights, so both steps add to the same gradient.
3. Final layer normalization: calculate dx, and add the gradients of its scale and shift.
4. The blocks, from block N down to block 1. In each block:
   1. The MLP part first, because the forward pass did it last:
      project back, GELU, expand and layer normalization, in this order.
   2. Then the attention part: projection, causal self-attention, query, key, value and layer normalization.
   3. The residual connection: in the forward pass, each part added its result to x.
      In the backward pass, dx passes through the residual unchanged, and each part adds its own gradient to dx.
      So the gradient of the loss also reaches the first blocks directly, through the residual path of each block.
5. Token and position embedding: add dx of each position to the row of its token and to the row of its position.

Before the next group of batches, the loop sets every gradient to 0. Otherwise the new gradients would add to the old ones.

## The rule of one linear layer

Most of the time of the backward pass goes into the linear layers (query, key, value; projection; expand; project back; output layer).
The picture shows the rule with numbers, for one token and one output y of a layer.
x1, x2 and x3 are the input of the layer for this token (3 numbers in the picture).
Inside a block, this input is the output of a layer normalization, or the 4C numbers after the GELU.
w1, w2 and w3 are the weights of the output y.
In the model, the input of a layer has C or 4C numbers for each token, for example 768, and a layer has many outputs.

![One linear layer with numbers: forward, y = 0.5·2 + (−1)·1 + 2·3 + 1 = 7; backward with the gradient g = 0.1 of y, dx = g·w and dw = g·x on each edge, db = g; then the same rule for all tokens as matrix products](../img/gpt-backward-linear.svg)

1. Forward: y = w1·x1 + w2·x2 + w3·x3 + b. With the numbers of the picture, y = 7.
2. Backward: g, the gradient of y (here 0.1), comes back from the steps after this layer. The gradient goes back along each edge:
   - The gradient of an input is g × the weight of its edge: dx1 = 0.1 · 0.5 = 0.05.
     If x1 changes by a small amount, y changes by 0.5 times that amount, so the loss changes by g · 0.5 times that amount.
   - The gradient of a weight is g × the input of its edge: dw1 = 0.1 · 2 = 0.2.
   - The gradient of the bias is g.
3. A real layer has many outputs and B·T tokens. The same rule for all of them at once gives two matrix products:
   dinp = dout × W and dW += doutᵀ × inp. Thus the backward pass of a linear layer needs about twice the time of its forward pass.

- The layer writes dinp: the next backward step needs it.
- The layer adds to dW and db.
  With gradient accumulation, several batches run before AdamW, and the gradients of all of the batches add up.

## See also

These steps reverse the [GPT-2 Forward Pass](gpt-forward.md).
One head is in [Causal Self-Attention](gpt-attention.md).
[AdamW](../training/adamw.md) applies the gradients.
