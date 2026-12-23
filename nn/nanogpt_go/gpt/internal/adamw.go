package internal

// The defaults of AdamW, as in train.py.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	DefBeta1       = 0.9
	DefBeta2       = 0.95
	DefWeightDecay = 0.1
)

// AdamW are the settings of one AdamW step.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type AdamW struct {
	lr, beta1, beta2, weightDecay float64
}

// NewAdamW gives the settings of an AdamW step with a learning rate. The other values are the
// defaults of train.py.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NewAdamW(lr float64) AdamW {
	return AdamW{lr: lr, beta1: DefBeta1, beta2: DefBeta2, weightDecay: DefWeightDecay}
}

// WithBetas gives a with the rates of the first and the second moment. The default is 0.9,
// 0.95.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (a AdamW) WithBetas(beta1, beta2 float64) AdamW {
	a.beta1, a.beta2 = beta1, beta2

	return a
}

// WithWeightDecay gives a with the weight decay of the matrices. The default is 0.1.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (a AdamW) WithWeightDecay(weightDecay float64) AdamW {
	a.weightDecay = weightDecay

	return a
}
