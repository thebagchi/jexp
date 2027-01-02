package internal

// The variants of the float dot4 and decode kernels of the quantized matrices (quant.go),
// for the tests and the benchmarks of all variants, as the values kernels of the KV cache
// (AxpyVariants). The kernel sets use the fastest (dot4q8, dot4q4, decode8, decode4).

// QDotVariant is one algorithm (a variant) of a float dot4 kernel of a quantized matrix:
// name is kind/algorithm/set, same is the name of the variant that gives the same bits
// ("" if none).
//
// Revisions:
//   - 2027-01-02 12:22: initial creation
type QDotVariant struct {
	name string
	kind QKind
	same string
	fn   func(a *QDotArgs)
}

// DecodeVariant is one algorithm (a variant) of a decode kernel of a quantized matrix:
// name is kind/algorithm/set, same is the name of the variant that gives the same bits.
//
// Revisions:
//   - 2027-01-02 12:22: initial creation
type DecodeVariant struct {
	name string
	kind QKind
	same string
	fn   func(y []float32, q []byte, scales []float32)
}

// The names of the go variants that the variants of the other sets name as same.
//
// Revisions:
//   - 2027-01-02 12:22: initial creation
const (
	SameDecodeQ8Go = "q8/go"
	SameDecodeQ4Go = "q4/go"
)

// QDotVariants gives all variants of the float dot4 kernels: the go set (GoQDotVariants)
// and the sets of this CPU (SimdQDotVariants).
//
// No benchmark: a list.
//
// Revisions:
//   - 2027-01-02 12:22: initial creation
func QDotVariants() []QDotVariant {
	return append(GoQDotVariants(), SimdQDotVariants()...)
}

// GoQDotVariants gives the variants of the go set.
//
// No benchmark: a list.
//
// Revisions:
//   - 2027-01-02 12:22: initial creation
func GoQDotVariants() []QDotVariant {
	return []QDotVariant{
		{"q8/go", QKindQ8, "", Dot4Q8Go},
		{"q4/go", QKindQ4, "", Dot4Q4Go},
	}
}

// DecodeVariants gives all variants of the decode kernels: the go set (GoDecodeVariants)
// and the sets of this CPU (SimdDecodeVariants).
//
// No benchmark: a list.
//
// Revisions:
//   - 2027-01-02 12:22: initial creation
func DecodeVariants() []DecodeVariant {
	return append(GoDecodeVariants(), SimdDecodeVariants()...)
}

// GoDecodeVariants gives the variants of the go set.
//
// No benchmark: a list.
//
// Revisions:
//   - 2027-01-02 12:22: initial creation
func GoDecodeVariants() []DecodeVariant {
	return []DecodeVariant{
		{SameDecodeQ8Go, QKindQ8, SameDecodeQ8Go, DecodeQ8Go},
		{SameDecodeQ4Go, QKindQ4, SameDecodeQ4Go, DecodeQ4Go},
	}
}
