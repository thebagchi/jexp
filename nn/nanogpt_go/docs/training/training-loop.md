# The Training Loop

Training changes the weights, iteration after iteration, so that the model predicts the next token better.
Each iteration takes random batches of the training text, runs the forward pass and the backward pass on each batch, and then takes one AdamW step.
From time to time it measures the loss on the training stream and on the validation stream, and it saves the model.

## Symbols

| Symbol | Meaning |
|---|---|
| B | The rows of a batch. A usual GPT-2 124M recipe uses 12. |
| T | The tokens of a row (the block size). The same recipe uses 1,024. |
| batch | B rows of T tokens: the inputs x and the targets y. |
| micro-step | The forward pass and the backward pass of one batch. |
| accumulation | The number of micro-steps in one iteration. The usual recipe uses 40. |
| iteration | The micro-steps, the clip, and one AdamW step. |
| train.bin, val.bin | The training stream and the validation stream (see [The Data Files](data.md)). |

## One batch

![One batch: two random windows of 8 tokens of the token stream; the input x of each row, and the target y, the same tokens moved by one](../img/training-batch.svg)

1. Each row takes a random start in the training stream.
2. The input x is the T tokens from that start.
3. The target y is the T tokens from start + 1: the token after each token of x.
4. The forward pass gives a loss at each of the B × T positions. The loss of the batch is their mean.

One seed draws the same windows on every run that uses the same settings.

## One iteration

![The training loop: one iteration with 4 micro-steps to scale, forward 12.6 ms and backward 26.5 ms each, then the clip and AdamW 0.6 ms; and the whole run with an evaluation every 2,000 iterations](../img/training-timeline.svg)

1. The learning rate of the iteration comes from the schedule (see [AdamW](adamw.md#the-learning-rate)).
2. The loop sets every gradient to 0.
3. For each micro-step, the forward pass gives the loss, and the backward pass adds the gradients of that batch. The backward pass scales each gradient by 1 / (B · T · accumulation).
4. The clip: when the norm of all gradients is greater than 1, the clip multiplies every gradient by 1 / norm.
5. One AdamW step changes every weight.

The times in the picture are one small model: 4 layers, width 128, B = 12, T = 64.
They show the shape of an iteration. The backward pass takes about twice as long as the forward pass. The clip and AdamW are a small part of the iteration.

## Gradient accumulation

The gradients of the micro-steps add up. The scale on each micro-step makes the sum a mean over all of the tokens.
Forty micro-steps of B = 12 have the same gradient as one batch of 480 rows, and the model stores the activations of 12 rows only.
In the usual recipe, one iteration sees 40 × 12 × 1,024 = 491,520 tokens.

## Evaluation

At iteration 0, and then every 2,000 iterations:

1. The forward pass runs on 200 random batches of the training stream, and on 200 of the validation stream. There is no backward pass.
2. The mean loss of each stream is the score of the model at that iteration.
3. The loop saves the model after an iteration that changed the weights. A run can save on every such iteration, or only when the validation loss is lower than the best so far. Iteration 0 is a measurement of the starting weights.

An exact evaluation of the validation stream reads every token once, in order, and can report the loss in bits per byte.
An evaluation between training steps keeps the training buffers, because the next backward pass still needs them (see [The Memory of the Model](../model/memory.md)).

## A usual recipe

| Setting | Value |
|---|---|
| Rows of a batch (B) | 12 |
| Tokens of a row (T) | 1,024 |
| Micro-steps of an iteration | 40 |
| Iterations | 600,000 |
| Learning rate | 6e−4, down to 6e−5, with a warm-up of 2,000 iterations |
| AdamW | β1 = 0.9, β2 = 0.95, weight decay 0.1 |
| Gradient clip | 1 |
| Evaluation | every 2,000 iterations, 200 batches |
| Seed | 1337 |

These are the usual settings for GPT-2 124M. A smaller model uses a smaller B, T and width, and the loop is the same.

## See also

The batch comes from [The Data Files](data.md).
The passes are in the [GPT-2 Forward Pass](../model/gpt-forward.md) and the [GPT-2 Backward Pass](../model/gpt-backward.md).
The weight step is in [AdamW](adamw.md).
The bytes of the buffers are in [The Memory of the Model](../model/memory.md).
