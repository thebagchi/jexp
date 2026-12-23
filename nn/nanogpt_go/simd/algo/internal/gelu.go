package internal

// Half is 0.5 in the GELU formulas.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	Half = 0.5
)

// InvSqrt2 is 1/sqrt(2) and InvSqrt2Pi is 1/sqrt(2*pi), for the exact GELU.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	InvSqrt2   = 0.7071067811865476
	InvSqrt2Pi = 0.3989422804014327
)

// GeluForwardGo is the GELU forward pass in pure Go: out = x * Phi(x).
//
// Benchmark: BenchmarkGeluForward.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func GeluForwardGo(out, inp []float32) {
	out = out[:len(inp)]
	for i, x := range inp {
		out[i] = x * NormCDF(x)
	}
}

// GeluBackwardGo is the GELU backward pass in pure Go: dinp = (Phi(x) + x * phi(x)) *
// dout.
//
// Benchmark: BenchmarkGeluBackward.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func GeluBackwardGo(dinp, inp, dout []float32) {
	dinp, dout = dinp[:len(inp)], dout[:len(inp)]
	for i, x := range inp {
		pdf := Expf(-Half*x*x) * InvSqrt2Pi
		dinp[i] = (NormCDF(x) + x*pdf) * dout[i]
	}
}
