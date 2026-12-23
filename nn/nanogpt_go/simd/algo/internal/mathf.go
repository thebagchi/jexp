package internal

// float32 versions of exp and erf for the softmax and the GELU. math.Exp and math.Erf
// are float64 and exact to 1 ulp, but slow; float32 precision is sufficient here.
//
// Expf: the method of expf in the Cephes library. x = n*ln2 + r with |r| <= ln2/2; e^r
// comes from a polynomial of degree 6; 2^n goes into the exponent bits. The relative
// error is less than 2 ulp of float32 (mathf_internal_test.go).
//
// Erff and NormCDF: formula 7.1.26 of Abramowitz and Stegun, erf(x) = 1 - (a1 t + ... + a5 t^5)
// * exp(-x^2) with t = 1 / (1 + p x). The absolute error of the formula is 1.5e-7;
// with float32 arithmetic it is less than 6e-7 (4 ulp of float32 at 1).

import (
	"math"
)

// ExpMax and ExpMin are the limits of Expf: above ExpMax the result is +Inf; below
// ExpMin it is 0 (the denormal numbers are not used).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	ExpMax = 88.72283
	ExpMin = -87.33654
)

// Log2e is 1/ln(2); Ln2Hi + Ln2Lo is ln(2) in two parts, for an exact n*ln(2).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	Log2e = 1.44269504088896341
	Ln2Hi = 0.693359375
	Ln2Lo = -2.12194440e-4
)

// ExpP0..ExpP5 are the polynomial coefficients of e^r.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	ExpP0 = 1.9875691500e-4
	ExpP1 = 1.3981999507e-3
	ExpP2 = 8.3334519073e-3
	ExpP3 = 4.1665795894e-2
	ExpP4 = 1.6666665459e-1
	ExpP5 = 5.0000001201e-1
)

// ExpBias and MantBits build 2^n as a float32: the exponent bits are (n + 127) << 23.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	ExpBias  = 127
	MantBits = 23
)

// SignBit is the bit number of the sign of a float32.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	SignBit = 31
)

// ErfP and ErfA1..ErfA5 are the constants of Abramowitz and Stegun 7.1.26.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	ErfP  = 0.3275911
	ErfA1 = 0.254829592
	ErfA2 = -0.284496736
	ErfA3 = 1.421413741
	ErfA4 = -1.453152027
	ErfA5 = 1.061405429
)

// Expf gives e^x as float32.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func Expf(x float32) float32 {
	switch {
	case x != x: // NaN
		return x
	case x > ExpMax:
		return float32(math.Inf(1))
	case x < ExpMin:
		return 0
	}

	var (
		n = float32(math.Floor(float64(x*Log2e + Half)))
		r = x - n*Ln2Hi - n*Ln2Lo
		p = ((((ExpP0*r+ExpP1)*r+ExpP2)*r+ExpP3)*r+ExpP4)*r + ExpP5
	)

	p = p*r*r + r + 1

	// n is -126..128; 2^128 is not a float32, so that case uses 2^127 * 2
	if n > ExpBias {
		return p * Pow2(n-1) * Pow2(1)
	}

	return p * Pow2(n)
}

// Pow2 gives 2^n for an integer n in -126..127.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Pow2(n float32) float32 {
	return math.Float32frombits(uint32(n+ExpBias) << MantBits)
}

// Erff gives erf(x) as float32.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Erff(x float32) float32 {
	if x < 0 {
		return ErfcPos(-x) - 1
	}

	return 1 - ErfcPos(x)
}

// NormCDF gives Phi(x) = (1 + erf(x/sqrt(2))) / 2, the normal distribution function of
// the GELU. For x < 0 it uses erfc directly, without the cancellation in 1 + erf(x).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NormCDF(x float32) float32 {
	tail := Half * ErfcPos(Abs32(x)*InvSqrt2)
	if x < 0 {
		return tail
	}

	return 1 - tail
}

// ErfcPos gives erfc(x) = 1 - erf(x) for x >= 0.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func ErfcPos(x float32) float32 {
	var (
		t    = 1 / (1 + ErfP*x)
		poly = ((((ErfA5*t+ErfA4)*t+ErfA3)*t+ErfA2)*t + ErfA1) * t
	)

	return poly * Expf(-x*x)
}

// Abs32 gives |x|.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Abs32(x float32) float32 {
	return math.Float32frombits(math.Float32bits(x) &^ (1 << SignBit))
}
