package internal

import "math"

// The index of each uniform value in AdamArgs.u, in the order that the assembly code
// loads them (adamw.h): beta1, 1 - beta1, beta2, 1 - beta2, 1/sqrt(1 - beta2^step), eps,
// lr/(1 - beta1^step) and 1 - lr*wd.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	AdamB1 = iota
	AdamOneMinusB1
	AdamB2
	AdamOneMinusB2
	AdamInvSqrtBC2
	AdamEps
	AdamStepSize
	AdamDecay
	AdamUniforms
)

// AdamArgs are the arguments of an AdamW kernel: the parameters p, the gradients g and
// the moments m and v of one tensor (or of a part of it), and the uniform values of the
// step. The assembly code (adamw_*.s) reads the fields by name (go_asm.h).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2027-01-02 12:50: the assembly reads the fields by name (go_asm.h)
type AdamArgs struct {
	p   []float32
	g   []float32
	m   []float32
	v   []float32
	u   [AdamUniforms]float32
	bc1 float64
}

// SetBetas sets the moment rates beta1 and beta2, the epsilon of the denominator and the
// step count (1 for the first step), for the bias correction. It does not check them:
// beta1 and beta2 in 0..1 (not 1) and step 1 or more, else the step size is +Inf or NaN.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 16:00: the preconditions
func (a *AdamArgs) SetBetas(beta1, beta2, eps float64, step int) {
	bc2 := 1 - math.Pow(beta2, float64(step))
	a.bc1 = 1 - math.Pow(beta1, float64(step))
	a.u[AdamB1], a.u[AdamOneMinusB1] = float32(beta1), float32(1-beta1)
	a.u[AdamB2], a.u[AdamOneMinusB2] = float32(beta2), float32(1-beta2)
	a.u[AdamInvSqrtBC2] = float32(1 / math.Sqrt(bc2))
	a.u[AdamEps] = float32(eps)
}

// SetRate sets the learning rate and the weight decay. Call it after SetBetas.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (a *AdamArgs) SetRate(lr, weightDecay float64) {
	a.u[AdamStepSize] = float32(lr / a.bc1)
	a.u[AdamDecay] = float32(1 - lr*weightDecay)
}

// SetTensors sets the parameters, the gradients and the two moments: slices of the same
// length. If g, m or v is shorter than p, Part and AdamW panic.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 16:00: the preconditions
func (a *AdamArgs) SetTensors(p, g, m, v []float32) {
	a.p, a.g, a.m, a.v = p, g, m, v
}

// Len gives the number of parameters.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (a *AdamArgs) Len() int {
	return len(a.p)
}

// Part gives the arguments for the values s to e-1. It panics if a slice is too short;
// the assembly code has no bounds checks.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (a *AdamArgs) Part(s, e int) AdamArgs {
	return AdamArgs{
		p:   a.p[s:e],
		g:   a.g[s:e],
		m:   a.m[s:e],
		v:   a.v[s:e],
		u:   a.u,
		bc1: a.bc1,
	}
}

// AdamWGo is the AdamW step in pure Go, as torch.optim.AdamW: p = p*(1 - lr*wd) -
// lr/bc1 * m / (sqrt(v)/sqrt(bc2) + eps), after the update of m and v.
//
// Benchmark: BenchmarkAdamW.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func AdamWGo(a *AdamArgs) {
	n := len(a.p)
	p, g, m, v := a.p, a.g[:n], a.m[:n], a.v[:n]
	u := &a.u

	for i := range p {
		var (
			gi  = g[i]
			mi  = u[AdamB1]*m[i] + u[AdamOneMinusB1]*gi
			vi  = u[AdamB2]*v[i] + u[AdamOneMinusB2]*gi*gi
			den = float32(math.Sqrt(float64(vi)))*u[AdamInvSqrtBC2] + u[AdamEps]
		)

		m[i], v[i] = mi, vi
		p[i] = p[i]*u[AdamDecay] - u[AdamStepSize]*(mi/den)
	}
}
