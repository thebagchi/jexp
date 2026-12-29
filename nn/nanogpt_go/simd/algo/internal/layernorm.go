package internal

import (
	"math"
)

// NormArgs are the arguments of the layernorm kernels for one row: the input x and the
// weight w; for the forward pass the output out, the bias b (or empty) and the epsilon
// eps; for the backward pass the gradient dout, the input gradient dinp (added to) and
// the gradients dw and db of the weight and the bias (added to). The forward pass
// writes mean and rstd (1/std); the backward pass reads them. The assembly code reads
// the fields at fixed offsets (layernorm_arm64.s, layernorm.h): x 0, w 24, b 48, out 72,
// dout 96, dinp 120, dw 144, db 168, mean 192, rstd 196, eps 200.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-25 13:30: the offsets are also those of layernorm.h (amd64)
type NormArgs struct {
	x, w       []float32
	b, out     []float32
	dout, dinp []float32
	dw, db     []float32
	mean, rstd float32
	eps        float64
}

// SetRow sets the input row x (n = len(x) values) and the weight w (at least n values,
// else NormForward and NormBackward panic).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 16:00: the preconditions
func (a *NormArgs) SetRow(x, w []float32) {
	a.x, a.w = x, w
}

// SetForward sets the output row, the bias (or empty) and the epsilon. out and a bias have
// at least len(x) values, else NormForward panics.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 16:00: the preconditions
func (a *NormArgs) SetForward(out, b []float32, eps float64) {
	a.out, a.b, a.eps = out, b, eps
}

// SetBackward sets the gradients: dout and dinp of the row, dw and db of the weight and
// the bias. Each has at least len(x) values (db also without a bias), else NormBackward
// panics.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 16:00: the preconditions
func (a *NormArgs) SetBackward(dinp, dout, dw, db []float32) {
	a.dinp, a.dout, a.dw, a.db = dinp, dout, dw, db
}

// SetStats sets the mean and 1/std of the row (for the backward pass).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (a *NormArgs) SetStats(mean, rstd float32) {
	a.mean, a.rstd = mean, rstd
}

// Stats gives the mean and 1/std of the row (after the forward pass).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (a *NormArgs) Stats() (float32, float32) {
	return a.mean, a.rstd
}

// SumLanes is the number of partial sums in MeanVar (NormGradSums has 2): the CPU adds
// into independent sums at the same time, and does not wait for each addition before
// the next one.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	SumLanes = 4
)

// NormForwardGo normalizes the row to mean 0 and variance 1 (in float64), then applies
// the weight and the bias.
//
// Benchmark: BenchmarkNormForward.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func NormForwardGo(a *NormArgs) {
	var (
		x = a.x
		o = a.out[:len(x)]
		w = a.w[:len(x)]
	)

	mean, variance := MeanVar(x)
	rstd := 1.0 / math.Sqrt(variance+a.eps)

	for j, v := range x {
		o[j] = float32((float64(v)-mean)*rstd) * w[j]
	}

	if len(a.b) > 0 {
		b := a.b[:len(x)]
		for j := range o {
			o[j] += b[j]
		}
	}

	a.mean, a.rstd = float32(mean), float32(rstd)
}

// MeanVar gives the mean and the variance (divided by n, not n-1) of x.
//
// Benchmark: BenchmarkNormForward.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func MeanVar(x []float32) (float64, float64) {
	var s0, s1, s2, s3 float64

	n4 := len(x) &^ (SumLanes - 1)
	for j := 0; j < n4; j += SumLanes {
		v := (*[SumLanes]float32)(x[j:])
		s0 += float64(v[0])
		s1 += float64(v[1])
		s2 += float64(v[2])
		s3 += float64(v[3])
	}

	mean := (s0 + s1) + (s2 + s3)
	for _, v := range x[n4:] {
		mean += float64(v)
	}

	mean /= float64(len(x))
	s0, s1, s2, s3 = 0, 0, 0, 0

	for j := 0; j < n4; j += SumLanes {
		v := (*[SumLanes]float32)(x[j:])
		d0, d1 := float64(v[0])-mean, float64(v[1])-mean
		d2, d3 := float64(v[2])-mean, float64(v[3])-mean
		s0 += d0 * d0
		s1 += d1 * d1
		s2 += d2 * d2
		s3 += d3 * d3
	}

	variance := (s0 + s1) + (s2 + s3)

	for _, v := range x[n4:] {
		dv := float64(v) - mean
		variance += dv * dv
	}

	return mean, variance / float64(len(x))
}

// NormBackwardGo adds the input gradient of the row to dinp, and the weight and bias
// gradients of the row to dw and db.
//
// Benchmark: BenchmarkNormBackward.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func NormBackwardGo(a *NormArgs) {
	var (
		x  = a.x
		d  = a.dout[:len(x)]
		di = a.dinp[:len(x)]
		w  = a.w[:len(x)]
	)

	dw, db := a.dw[:len(x)], a.db[:len(x)]
	m, rs := a.mean, a.rstd
	n := float32(len(x))
	dnormMean, dnormNormMean := NormGradSums(x, d, w, m)
	dnormMean /= n
	dnormNormMean = dnormNormMean * rs / n

	for j := range x {
		norm := (x[j] - m) * rs
		di[j] += (w[j]*d[j] - dnormMean - norm*dnormNormMean) * rs
		dw[j] += d[j] * norm
		db[j] += d[j]
	}
}

// NormGradSums gives the sums over a row of the layernorm backward pass: of
// dnorm = w*d and of dnorm*(x - m).
//
// Benchmark: BenchmarkNormBackward.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func NormGradSums(x, d, w []float32, m float32) (float32, float32) {
	var s0, s1, c0, c1 float32

	n2 := len(x) &^ 1
	d, w = d[:len(x)], w[:len(x)]

	for j := 0; j < n2; j += 2 {
		dn0, dn1 := w[j]*d[j], w[j+1]*d[j+1]
		s0 += dn0
		s1 += dn1
		c0 += dn0 * (x[j] - m)
		c1 += dn1 * (x[j+1] - m)
	}

	sum, sumCross := s0+s1, c0+c1

	for j := n2; j < len(x); j++ {
		dnorm := w[j] * d[j]
		sum += dnorm
		sumCross += dnorm * (x[j] - m)
	}

	return sum, sumCross
}
