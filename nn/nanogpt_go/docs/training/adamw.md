# AdamW

AdamW changes the weights after the backward pass.
The backward pass gives the gradient g of each weight (see [the backward pass](../model/gpt-backward.md)).
A plain step would be p = p − lr · g. AdamW does three further things:

1. It keeps two means for each weight: m, the mean of the recent gradients, and v, the mean of their squares.
2. It divides m by √v. The change of each weight is then about lr, for a small gradient and for a large one.
3. It makes every matrix a little smaller on each step (the weight decay).

The same steps run for each of the 124 million weights of GPT-2 124M. AdamW changes each weight on its own.

## Symbols

| Symbol | Meaning |
|---|---|
| p | One weight (parameter) of the model. On this page, p is a weight. On the [backward pass](../model/gpt-backward.md) page, p is the probabilities. |
| g | The gradient of p from the backward pass. |
| t | The step number: 1 on the first step. |
| m | The first moment: the mean of the recent gradients. It starts at 0. |
| v | The second moment: the mean of the recent squares of the gradients. It starts at 0. |
| β1, β2 | How slowly m and v change. The usual values are 0.9 and 0.95. |
| m̂, v̂ | m and v after the bias correction. |
| lr | The learning rate of this step (see [below](#the-learning-rate)). |
| wd | The weight decay: 0.1 for the matrices, 0 for the other weights. |
| ε | 1e−8. It keeps the division off zero. |

## One step, with numbers

![One AdamW step of one parameter with numbers: the gradient 0.2 gives m = 0.02 and v = 0.002, the bias correction gives 0.2 and 0.04, the change is 0.01 and the new parameter is 0.4895; and a table of the first 5 steps](../img/adamw-step.svg)

The picture uses p = 0.5, lr = 0.01 (large, so the change is easy to see) and wd = 0.1.

1. First moment: m = β1 · m + (1 − β1) · g. On step 1: m = 0.9 · 0 + 0.1 · 0.2 = 0.02.
2. Second moment: v = β2 · v + (1 − β2) · g². On step 1: v = 0.95 · 0 + 0.05 · 0.04 = 0.002.
3. Bias correction: m̂ = m / (1 − β1ᵗ) and v̂ = v / (1 − β2ᵗ). On step 1: m̂ = 0.02 / 0.1 = 0.2 and v̂ = 0.002 / 0.05 = 0.04.
4. Change: lr · m̂ / (√v̂ + ε) = 0.01 · 0.2 / 0.2 = 0.01.
5. New parameter: p · (1 − lr · wd) − change = 0.5 · 0.999 − 0.01 = 0.4895.

On step 1, m̂ = g and √v̂ = |g|, so the change is lr times the sign of g.
On later steps, m̂ / √v̂ stays near 1 when the gradients agree, and near 0 when they change sign often.
Step 3 of the table has g = −0.1, and p still goes down: m remembers the earlier positive gradients.

## The bias correction

![The first moment of a made-up gradient, 0.2 plus noise, over 40 steps: m without the bias correction starts at 0 and needs about 20 steps to reach 0.2; m̂ with the bias correction is near 0.2 from step 1](../img/adamw-moments.svg)

m and v start at 0, so the first steps make them too small.
After t steps, the weights of all gradients in m add up to 1 − β1ᵗ, which is less than 1.
Dividing by 1 − β1ᵗ corrects that. On step 1 the divisor is 0.1, on step 10 it is 0.65, and on step 50 it is 0.99.
v gets the same correction with β2.
The picture uses made-up gradients.

## The weight decay

Weight decay multiplies each matrix weight by (1 − lr · wd).
With lr = 6e−4 and wd = 0.1, each step multiplies the weight by 0.99994.
A weight stays large only while its gradients keep it large.

Weight decay applies to the matrices: the token embedding, the position embedding, and the four weight matrices of each block.
AdamW does not decay the biases, or the scale and shift of the layer normalizations.
The decay is decoupled, which is the W in AdamW: it changes p directly. The division by √v̂ does not scale it.

## The gradient clip

Before AdamW, the norm of all gradients is √(the sum of g² over every weight).
When the norm is greater than 1, the clip multiplies every gradient by 1 / norm.
One bad batch then cannot take a very large step.

## The learning rate

![The learning rate of each iteration: a linear warm-up to 6e−4 in the first 2,000 iterations, then a cosine decay down to 6e−5 at iteration 600,000](../img/adamw-lr.svg)

The picture is the usual schedule for GPT-2 124M. The lengths and the two rates are choices.

1. Warm-up: over the first 2,000 iterations, lr rises in a straight line from 0 to 6e−4.
2. Cosine decay: from iteration 2,000 to 600,000, lr follows half a cosine wave down to 6e−5.
3. After the decay, lr stays at 6e−5.

With no schedule, lr stays at one value for the whole run.

## Memory

AdamW keeps m and v for every weight: two more copies of the model.

| Buffer | GPT-2 124M |
|---|---|
| The weights p | 124 million × 4 bytes = 498 MB |
| The gradients g | 498 MB |
| m and v | 2 × 498 MB = 996 MB |
| Together | about 2 GB, before the activations |

m and v appear at the first step. Writing text uses neither them nor the gradients.

## See also

The gradient of a weight comes from the [GPT-2 Backward Pass](../model/gpt-backward.md).
One iteration of [The Training Loop](training-loop.md) clips that gradient and then takes this step.
