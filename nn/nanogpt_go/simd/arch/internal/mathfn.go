package internal

import (
	"math"
)

// The math functions of the pseudocode of the SVML intrinsics, which have no instruction:
// they work in float64, which is exact enough for floats of up to 64 bits as the SVML
// itself is not exact.

// Math1 applies a function of float64 to x; the result keeps the format of x.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Math1(x V, f func(float64) float64) V {
	r := RealOfV(x)
	if r.nan {
		return RealV(r)
	}

	v, _ := r.f.Float64()

	return RealV(RealOf(f(v), r.format))
}

// Math2 applies a function of two float64 to x and y; the result keeps the format of x.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Math2(x, y V, f func(float64, float64) float64) V {
	r, s := RealOfV(x), RealOfV(y)
	if r.nan || s.nan {
		return RealV(PickNaN(r, s))
	}

	a, _ := r.f.Float64()
	b, _ := s.f.Float64()

	return RealV(RealOf(f(a, b), r.format))
}

// Degrees gives the function of radians as a function of degrees.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Degrees(f func(float64) float64) func(float64) float64 {
	return func(x float64) float64 {
		return f(x * math.Pi / HalfTurn)
	}
}

// HalfTurn is the degrees of pi radians.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	HalfTurn = 180
)

// E gives the number e.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func E() V {
	return RealV(RealOf(math.E, KU))
}

// PI gives the number pi.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func PI() V {
	return RealV(RealOf(math.Pi, KU))
}

// INF gives positive infinity.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func INF() V {
	return RealV(RealOf(math.Inf(1), KU))
}

// NaN gives a NaN.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NaN() V {
	return RealV(NaNReal(KU))
}

// QNAN_Indefinite gives the default NaN of x86.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func QNAN_Indefinite() V {
	return RealV(NaNReal(KU))
}

// LOG gives the natural logarithm of x.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func LOG(x V) V {
	return Math1(x, math.Log)
}

// EXP gives e to the power x.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func EXP(x V) V {
	return Math1(x, math.Exp)
}

// ERF gives the error function of x.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ERF(x V) V {
	return Math1(x, math.Erf)
}

// ERFC gives the complementary error function of x.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ERFC(x V) V {
	return Math1(x, math.Erfc)
}

// SIN gives the sine of x radians.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SIN(x V) V {
	return Math1(x, math.Sin)
}

// COS gives the cosine of x radians.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func COS(x V) V {
	return Math1(x, math.Cos)
}

// TAN gives the tangent of x radians.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func TAN(x V) V {
	return Math1(x, math.Tan)
}

// SIND gives the sine of x degrees.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SIND(x V) V {
	return Math1(x, Degrees(math.Sin))
}

// COSD gives the cosine of x degrees.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func COSD(x V) V {
	return Math1(x, Degrees(math.Cos))
}

// TAND gives the tangent of x degrees.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func TAND(x V) V {
	return Math1(x, Degrees(math.Tan))
}

// SINH gives the hyperbolic sine of x.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SINH(x V) V {
	return Math1(x, math.Sinh)
}

// COSH gives the hyperbolic cosine of x.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func COSH(x V) V {
	return Math1(x, math.Cosh)
}

// TANH gives the hyperbolic tangent of x.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func TANH(x V) V {
	return Math1(x, math.Tanh)
}

// ASIN gives the arcsine of x in radians.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ASIN(x V) V {
	return Math1(x, math.Asin)
}

// ACOS gives the arccosine of x in radians.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ACOS(x V) V {
	return Math1(x, math.Acos)
}

// ATAN gives the arctangent of x in radians.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ATAN(x V) V {
	return Math1(x, math.Atan)
}

// ATAN2 gives the angle of the point (x, y) in radians, for ATAN2(y, x).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ATAN2(y, x V) V {
	return Math2(y, x, math.Atan2)
}

// ASINH gives the inverse hyperbolic sine of x.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ASINH(x V) V {
	return Math1(x, math.Asinh)
}

// ACOSH gives the inverse hyperbolic cosine of x.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ACOSH(x V) V {
	return Math1(x, math.Acosh)
}

// ATANH gives the inverse hyperbolic tangent of x.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ATANH(x V) V {
	return Math1(x, math.Atanh)
}

// CubeRoot gives the cube root of x.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func CubeRoot(x V) V {
	return Math1(x, math.Cbrt)
}

// InvCubeRoot gives 1 over the cube root of x.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func InvCubeRoot(x V) V {
	return Math1(x, func(v float64) float64 {
		return 1 / math.Cbrt(v)
	})
}

// InvSQRT gives 1 over the square root of x.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func InvSQRT(x V) V {
	return Math1(x, func(v float64) float64 {
		return 1 / math.Sqrt(v)
	})
}

// CDFNormal gives the cumulative distribution function of the standard normal
// distribution at x.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func CDFNormal(x V) V {
	return Math1(x, func(v float64) float64 {
		return math.Erfc(-v/math.Sqrt2) * Half
	})
}

// InverseCDFNormal gives the inverse of CDFNormal at x.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func InverseCDFNormal(x V) V {
	return Math1(x, func(v float64) float64 {
		return math.Sqrt2 * math.Erfinv(2*v-1)
	})
}
