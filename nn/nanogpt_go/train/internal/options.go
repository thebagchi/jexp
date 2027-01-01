package internal

import (
	"io"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/progress"
)

// NewOptions gives the options to train on a data set: the folder dataset in the data root.
// All other options have the defaults of train.py.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NewOptions(dataset string) Options {
	o := Defaults()
	o.dataset = dataset

	return o
}

// WithOutDir gives o with the folder of the model file ckpt.bin. The default is "out".
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o Options) WithOutDir(dir string) Options {
	o.outDir = dir

	return o
}

// WithDataRoot gives o with the folder that contains the data sets. The default is
// "../nanogpt/data".
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o Options) WithDataRoot(dir string) Options {
	o.dataRoot = dir

	return o
}

// WithVocab gives o with the vocabulary file of the data set, for example
// "vocab/shk_docs_bytebpe.bin". The default "" is vocab/<dataset>.bin, or without it the GPT-2
// size (and vocab/gpt2.bin for the bits per byte). A model file keeps only the name of the data
// set: give the same file to sample and gguf with --vocab.
//
// Revisions:
//   - 2027-01-01 08:01: initial creation
func (o Options) WithVocab(path string) Options {
	o.vocab = path

	return o
}

// WithModelFile gives o with a model file to start from, for example "out-gpt2/ckpt.bin". The
// size of the model then comes from the file. The default is a new model.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o Options) WithModelFile(path string) Options {
	o.initFrom = path

	return o
}

// WithResume gives o set to continue the training of the model file in the out folder.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o Options) WithResume() Options {
	o.initFrom = InitResume

	return o
}

// WithLayers gives o with the number of layers, the number of heads and the width of a new
// model. The default is 12, 12, 768. Run gives an error for WithLayers with WithParams or
// WithDepth.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-30 11:00: sizeSet (not with WithParams)
//   - 2026-12-30 13:00: GivenSize in place of sizeSet
func (o Options) WithLayers(nLayer, nHead, nEmbd int) Options {
	o.nLayer, o.nHead, o.nEmbd = nLayer, nHead, nEmbd
	o.given |= GivenSize

	return o
}

// WithParams gives o with the size of a new model as a number of parameters, as the setting
// n_params (SizeFor: n_embd = 64 * n_layer, n_head = n_layer). Run gives an error for
// WithParams with WithLayers, or for a model that is not new.
//
// Revisions:
//   - 2026-12-30 11:00: initial creation
func (o Options) WithParams(n int) Options {
	o.nParams = Count(n)

	return o
}

// WithDepth gives o with the size of a new model from its number of layers, as the setting
// depth and --depth of nanochat: n_layer = n_head = depth, n_embd = 64 * depth. The
// training also calculates the schedule (Schedule): without WithMaxIters, the number of
// iterations from WithParamDataRatio; without WithDecayIters, the decay to the last
// iteration; without WithLearningRate or WithMinLR, that rate times sqrt(768 / n_embd).
// Run gives an error for WithDepth with WithLayers or WithParams, or for a model that is
// not new.
//
// Revisions:
//   - 2026-12-30 12:00: initial creation
//   - 2026-12-30 13:00: the schedule from the depth
func (o Options) WithDepth(depth int) Options {
	o.depth = depth

	return o
}

// WithParamDataRatio gives o with the number of training tokens for each scaling parameter
// of a model of WithDepth, as the setting target_param_data_ratio. The default is 12, as in
// nanochat. Run gives an error for WithParamDataRatio without WithDepth.
//
// Revisions:
//   - 2026-12-30 13:00: initial creation
func (o Options) WithParamDataRatio(ratio float64) Options {
	o.paramDataRatio = ratio
	o.given |= GivenRatio

	return o
}

// WithBias gives o with or without the bias vectors of a new model. The default is false.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o Options) WithBias(bias bool) Options {
	o.bias = bias

	return o
}

// WithBatch gives o with the number of sequences in a batch and the tokens in a sequence. The
// default is 12, 1024.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o Options) WithBatch(batchSize, blockSize int) Options {
	o.batchSize, o.blockSize = batchSize, blockSize

	return o
}

// WithAccumulation gives o with the number of batches in one iteration. The default is 40.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o Options) WithAccumulation(steps int) Options {
	o.gradientAccumulationSteps = steps

	return o
}

// WithMaxIters gives o with the number of the last iteration. The default is 600000.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-30 13:00: given (the schedule of WithDepth)
func (o Options) WithMaxIters(n int) Options {
	o.maxIters = n
	o.given |= GivenIters

	return o
}

// WithLearningRate gives o with the learning rate: the highest value of the schedule. The
// default is 6e-4.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-30 13:00: given (the schedule of WithDepth)
func (o Options) WithLearningRate(rate float64) Options {
	o.learningRate = rate
	o.given |= GivenRate

	return o
}

// WithMinLR gives o with the learning rate at the end of the schedule. The default is 6e-5.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-30 13:00: given (the schedule of WithDepth)
func (o Options) WithMinLR(rate float64) Options {
	o.minLR = rate
	o.given |= GivenMinRate

	return o
}

// WithWarmup gives o with the number of iterations in which the learning rate goes up from 0.
// The default is 2000.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o Options) WithWarmup(iters int) Options {
	o.warmupIters = iters

	return o
}

// WithDecayIters gives o with the iteration at which the learning rate arrives at its lowest
// value. The default is 600000.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-30 13:00: given (the schedule of WithDepth)
func (o Options) WithDecayIters(iters int) Options {
	o.lRDecayIters = iters
	o.given |= GivenDecay

	return o
}

// WithConstantRate gives o set to use the same learning rate in all iterations, without the
// schedule.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o Options) WithConstantRate() Options {
	o.decayLR = false

	return o
}

// WithAdamW gives o with the settings of the AdamW optimizer. The default is 0.9, 0.95, 0.1.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o Options) WithAdamW(beta1, beta2, weightDecay float64) Options {
	o.beta1, o.beta2, o.weightDecay = beta1, beta2, weightDecay

	return o
}

// WithGradClip gives o with the largest norm of the gradients; 0 does not clip. The default
// is 1.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o Options) WithGradClip(norm float64) Options {
	o.gradClip = norm

	return o
}

// WithEval gives o with an evaluation each interval iterations, on iters batches of the
// training data and of the validation data. The default is 2000, 200.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o Options) WithEval(interval, iters int) Options {
	o.evalInterval, o.evalIters = interval, iters

	return o
}

// WithEvalOnly gives o set to stop after the first evaluation, without training.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o Options) WithEvalOnly() Options {
	o.evalOnly = true

	return o
}

// WithExactEval gives o set to evaluate all tokens of val.bin one time, in order, in place of
// eval_iters random batches of val.bin. The log then also gives the bits per byte, if the
// vocabulary file vocab/<dataset>.bin exists. The training data still uses random batches.
//
// Revisions:
//   - 2026-12-18 17:32: initial creation
func (o Options) WithExactEval() Options {
	o.evalExact = true

	return o
}

// WithBestFit gives o set to train on rows of whole documents (bos_bestfit), as nanochat:
// each row starts with the start token of a document and has only whole documents, the
// largest that fit from a buffer of 1,000; when none fits, the shortest one is cut. The start
// token comes from the vocabulary file (DocumentStart), else it is <|endoftext|> of GPT-2.
// The evaluation also uses such rows, from a random place of each split.
//
// Revisions:
//   - 2026-12-31 17:55: initial creation
func (o Options) WithBestFit() Options {
	o.bosBestfit = true

	return o
}

// WithSaveBest gives o set to write the model file only when the validation loss is better.
// The default is to write it after each evaluation.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o Options) WithSaveBest() Options {
	o.alwaysSaveCheckpoint = false

	return o
}

// WithLogInterval gives o with a log line each n iterations. The default is 1.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o Options) WithLogInterval(n int) Options {
	o.logInterval = n

	return o
}

// WithLog gives o with the writer of the log; nil for no log. The default is standard
// output.
//
// Revisions:
//   - 2027-01-01 00:10: initial creation
func (o Options) WithLog(w io.Writer) Options {
	if w == nil {
		w = io.Discard
	}

	o.log = w

	return o
}

// WithProgress gives o with the function of the progress values: StepTrain, the iterations
// that are done of max_iters + 1 (as train.py, the iterations 0 to max_iters), after each
// iteration; nil for none.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
func (o Options) WithProgress(f progress.Func) Options {
	o.prog = f

	return o
}

// WithSeed gives o with the seed of the random numbers. The default is 1337.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o Options) WithSeed(seed int) Options {
	o.seed = seed

	return o
}
