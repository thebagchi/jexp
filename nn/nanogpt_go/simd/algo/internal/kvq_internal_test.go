package internal

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

// QRowKinds are the kinds of QRows.
//
// Revisions:
//   - 2027-01-01 21:03: initial creation
func QRowKinds() []QKind {
	return []QKind{QKindQ8, QKindQ4, QKindQ1}
}

// RandomQRowsOf gives rows of n random values (a fixed seed) as rows of the kind
// (EncodeRowQ of the go set).
//
// Revisions:
//   - 2027-01-01 21:03: initial creation (from RandomQRows)
func RandomQRowsOf(tb testing.TB, kind QKind, rows, n int) QRows {
	tb.Helper()

	var (
		rng    = rand.New(rand.NewPCG(7, 11))
		q      = make([]byte, QRowBytes(kind, rows*n))
		scales = make([]float32, rows*n/QRowBlock(kind))
		sums   = make([]int32, n/QBlock8)
		x      = RandomSlice(rng, rows*n)
	)

	r, err := NewQRowsOf(kind, q, scales, n)
	if err != nil {
		tb.Fatal(err)
	}

	for j := range rows {
		GoKernels().EncodeRowQ(r, j, x[j*n:], sums)
	}

	return r
}

// DecodeQRow gives the float32 values of row j of r, from the definition of each kind (not
// from the kernels): Q8 d * q, Q4 d * (q - 8) with value t in the low 4 bits of byte t of a
// block and value t+16 in the high 4 bits, Q1 +d for bit 1 and -d for bit 0.
//
// Revisions:
//   - 2027-01-01 21:03: initial creation
func DecodeQRow(r QRows, j int) []float32 {
	var (
		out   = make([]float32, r.n)
		q     = r.q[j*r.rb : (j+1)*r.rb]
		s     = r.scales[j*r.nb : (j+1)*r.nb]
		block = QRowBlock(r.kind)
	)

	for i := range out {
		d := s[i/block]

		switch r.kind {
		case QKindQ8:
			out[i] = d * float32(int8(q[i])) //nolint:gosec // the bits of an int8
		case QKindQ4:
			b, t := i/QBlock4, i%QBlock4
			v := q[b*QBlock4/2+t%(QBlock4/2)]

			if t >= QBlock4/2 {
				v >>= NibbleBits
			}

			out[i] = d * float32(int(v&NibbleMask)-Q4Zero)
		case QKindQ1:
			out[i] = -d

			if q[i/BitsPerByte]>>(i%BitsPerByte)&1 != 0 {
				out[i] = d
			}
		}
	}

	return out
}

// DecodeQVector gives the float32 values of x (d * q of each block).
//
// Revisions:
//   - 2027-01-01 21:03: initial creation
func DecodeQVector(x QVector) []float32 {
	out := make([]float32, len(x.q))

	for i, v := range x.q {
		q := int8(v) //nolint:gosec // the bits of an int8

		out[i] = x.scales[i/QBlock8] * float32(q)
	}

	return out
}

// CheckRowsQ compares DotRowsQ and AxpyRowsQ of k on the rows r with the float64 sums of
// the decoded values (DecodeQRow, DecodeQVector), within KernelTol.
//
// Revisions:
//   - 2027-01-01 21:03: initial creation
func CheckRowsQ(t *testing.T, k *Kernels, r QRows) {
	t.Helper()

	var (
		rows = r.Rows()
		n    = r.n
		rng  = rand.New(rand.NewPCG(7, 13))
		x    = RandomQVector(rng, n)
		xd   = DecodeQVector(x)
		p    = RandomSlice(rng, rows)
		got  = RandomSlice(rng, rows)
		want = make([]float32, rows)
		o    = RandomSlice(rng, n)
		ow   = make([]float64, n)
		a    QDotArgs
		name = fmt.Sprintf("%s %v rows=%d n=%d", k.name, r.kind, rows, n)
	)

	for i, v := range o {
		ow[i] = float64(v)
	}

	for j := range rows {
		var sum float64

		for i, v := range DecodeQRow(r, j) {
			sum += float64(v) * float64(xd[i])
			ow[i] += float64(p[j]) * float64(v)
		}

		want[j] = float32(sum)
	}

	k.DotRowsQ(&a, got, r, x)

	if !CloseTo(got, want) {
		t.Errorf("%s DotRowsQ: got %v, want %v", name, got, want)
	}

	k.AxpyRowsQ(o, r, p)

	for i, w := range ow {
		if math.Abs(float64(o[i])-w) > KernelTol*(1+math.Abs(w)) {
			t.Fatalf("%s AxpyRowsQ: value %d %v, want %v", name, i, o[i], w)
		}
	}
}

// TestKernelsQRows compares the row kernels of each kernel set and each kind of QRows with
// the decoded values, for row counts with and without a remainder of 4 and rows of 1..6
// blocks (2 and 3 blocks of 64 for Q1).
//
// Revisions:
//   - 2027-01-01 21:03: initial creation
func TestKernelsQRows(t *testing.T) {
	t.Parallel()

	for _, k := range AllKernels() {
		for _, kind := range QRowKinds() {
			for _, n := range []int{32, 64, 96, 128, 192} {
				if n%QRowBlock(kind) != 0 {
					continue
				}

				for _, rows := range []int{0, 1, 3, 4, 5, 9, 17} {
					CheckRowsQ(t, k, RandomQRowsOf(t, kind, rows, n))
				}
			}
		}
	}
}

// TestEncodeRowQ checks the error of EncodeRowQ of each kernel set for each kind: Q8 at
// most half a step (d/2), Q4 at most one step (|d|: the largest value of a block can be
// clamped at q = 15), Q1 exactly the sign of x times the mean of |x| of the block.
//
// Revisions:
//   - 2027-01-01 21:03: initial creation
func TestEncodeRowQ(t *testing.T) {
	t.Parallel()

	for _, k := range AllKernels() {
		for _, kind := range QRowKinds() {
			CheckEncoded(t, k, kind)
		}
	}
}

// CheckEncoded is TestEncodeRowQ for the kernel set k and the kind: two rows of 128 values.
//
// Revisions:
//   - 2027-01-01 21:21: initial creation
func CheckEncoded(t *testing.T, k *Kernels, kind QKind) {
	t.Helper()

	var (
		n = 128
		x = RandomSlice(rand.New(rand.NewPCG(3, 5)), 2*n)
	)

	r, err := NewQRowsOf(kind, make([]byte, QRowBytes(kind, 2*n)),
		make([]float32, 2*n/QRowBlock(kind)), n)
	if err != nil {
		t.Fatal(err)
	}

	for j := range 2 {
		k.EncodeRowQ(r, j, x[j*n:], make([]int32, n/QBlock8))

		if i := BadEncoded(r, j, x[j*n:(j+1)*n]); i >= 0 {
			t.Fatalf("%s %v row %d value %d: %v from %v", k.name, kind, j, i,
				DecodeQRow(r, j)[i], x[j*n+i])
		}
	}
}

// BadEncoded gives the first value of row j of r that is not in the error bound of
// TestEncodeRowQ (x are the encoded values), or -1.
//
// Revisions:
//   - 2027-01-01 21:03: initial creation (CheckEncoded)
//   - 2027-01-01 21:21: gives the index
func BadEncoded(r QRows, j int, x []float32) int {
	var (
		got   = DecodeQRow(r, j)
		block = QRowBlock(r.kind)
	)

	for b := range r.n / block {
		var (
			d    = float64(r.scales[j*r.nb+b])
			mean float64
		)

		for _, v := range x[b*block : (b+1)*block] {
			mean += math.Abs(float64(v)) / float64(block)
		}

		for i := b * block; i < (b+1)*block; i++ {
			var (
				e    = math.Abs(float64(got[i] - x[i]))
				sign = math.Copysign(1, float64(x[i]))
			)

			bad := map[QKind]bool{
				QKindQ8: e > math.Abs(d)/2*(1+KernelTol),
				QKindQ4: e > math.Abs(d)*(1+KernelTol),
				QKindQ1: math.Abs(float64(got[i])-sign*mean) > KernelTol*(1+mean),
			}[r.kind]

			if bad {
				return i
			}
		}
	}

	return -1
}

// BenchmarkDotRowsQ measures DotRowsQ of each kernel set and each kind over the keys of
// one head of a full KV cache (BenchT rows of BenchHead values, one after the other).
//
// Revisions:
//   - 2027-01-01 21:03: initial creation
func BenchmarkDotRowsQ(b *testing.B) {
	for _, kind := range QRowKinds() {
		var (
			rng    = BenchRng()
			keys   = RandomQRowsOf(b, kind, BenchT, BenchHead)
			x      = RandomQVector(rng, BenchHead)
			scores = make([]float32, BenchT)
			a      QDotArgs
		)

		for _, k := range AllKernels() {
			b.Run(fmt.Sprintf("%v/%s", kind, k.Name()), func(b *testing.B) {
				b.SetBytes(int64(len(keys.q) + len(keys.scales)*BytesPerFloat))

				for b.Loop() {
					k.DotRowsQ(&a, scores, keys, x)
				}
			})
		}
	}
}

// BenchmarkAxpyRowsQ measures AxpyRowsQ of each kernel set and each kind over the values
// of one head of a full KV cache.
//
// Revisions:
//   - 2027-01-01 21:03: initial creation
func BenchmarkAxpyRowsQ(b *testing.B) {
	for _, kind := range QRowKinds() {
		var (
			rng    = BenchRng()
			values = RandomQRowsOf(b, kind, BenchT, BenchHead)
			o      = make([]float32, BenchHead)
			p      = RandomSlice(rng, BenchT)
		)

		for _, k := range AllKernels() {
			b.Run(fmt.Sprintf("%v/%s", kind, k.Name()), func(b *testing.B) {
				b.SetBytes(int64(len(values.q) + len(values.scales)*BytesPerFloat))

				for b.Loop() {
					k.AxpyRowsQ(o, values, p)
				}
			})
		}
	}
}

// BenchmarkEncodeRowQ measures EncodeRowQ of each kernel set and each kind: the key of one
// GPT-2 position (12 heads of BenchHead values), as Store of one token and one layer.
//
// Revisions:
//   - 2027-01-01 21:03: initial creation
func BenchmarkEncodeRowQ(b *testing.B) {
	const heads = 12

	for _, kind := range QRowKinds() {
		var (
			rng  = BenchRng()
			r    = RandomQRowsOf(b, kind, heads, BenchHead)
			x    = RandomSlice(rng, heads*BenchHead)
			sums = make([]int32, BenchHead/QBlock8)
		)

		for _, k := range AllKernels() {
			b.Run(fmt.Sprintf("%v/%s", kind, k.Name()), func(b *testing.B) {
				b.SetBytes(int64(len(x) * BytesPerFloat))

				for b.Loop() {
					for h := range heads {
						k.EncodeRowQ(r, h, x[h*BenchHead:], sums)
					}
				}
			})
		}
	}
}

// TestAxpyVariants checks each variant of the values kernels (AxpyVariants) against the
// float64 sums of the decoded rows (within KernelTol), and the bits against its go variant
// where the variant has the same bits (same): rows of 1..3 chunks, 0..100 rows.
//
// Revisions:
//   - 2027-01-01 22:22: initial creation
func TestAxpyVariants(t *testing.T) {
	t.Parallel()

	var (
		all   = AxpyVariants()
		named = make(map[string]AxpyVariant, len(all))
	)

	for _, v := range all {
		named[v.name] = v
	}

	for _, v := range all {
		same := named[v.same]

		for _, chunks := range []int{1, 2, 3} {
			n := chunks * max(v.chunk, QRowBlock(v.kind))

			for _, rows := range []int{0, 1, 3, 17, 100} {
				CheckAxpyVariant(t, v, same, RandomQRowsOf(t, v.kind, rows, n))
			}
		}
	}
}

// CheckAxpyVariant is TestAxpyVariants for the variant v on the rows r; same is the go
// variant with the same bits (fn nil if none).
//
// Revisions:
//   - 2027-01-01 22:22: initial creation
func CheckAxpyVariant(t *testing.T, v, same AxpyVariant, r QRows) {
	t.Helper()

	var (
		rng  = rand.New(rand.NewPCG(5, 7))
		p    = RandomSlice(rng, r.Rows())
		o    = RandomSlice(rng, r.n)
		got  = slices.Clone(o)
		bits = slices.Clone(o)
		want = make([]float64, r.n)
	)

	for i, x := range o {
		want[i] = float64(x)
	}

	for j := range r.Rows() {
		for i, x := range DecodeQRow(r, j) {
			want[i] += float64(p[j]) * float64(x)
		}
	}

	v.fn(got, r, p)

	if same.fn != nil {
		same.fn(bits, r, p)
	}

	for i, w := range want {
		if math.Abs(float64(got[i])-w) > KernelTol*(1+math.Abs(w)) ||
			same.fn != nil && math.Float32bits(got[i]) != math.Float32bits(bits[i]) {
			t.Fatalf("%s, %d rows of %d: value %d %v, want %v (%s %v)",
				v.name, r.Rows(), r.n, i, got[i], w, v.same, bits[i])
		}
	}
}

// BenchmarkAxpyVariants measures each variant of the values kernels (AxpyVariants) over
// the values of one head of a full KV cache (BenchT rows of BenchHead values).
//
// Revisions:
//   - 2027-01-01 22:22: initial creation
func BenchmarkAxpyVariants(b *testing.B) {
	for _, v := range AxpyVariants() {
		var (
			r = RandomQRowsOf(b, v.kind, BenchT, BenchHead)
			o = make([]float32, BenchHead)
			p = RandomSlice(BenchRng(), BenchT)
		)

		b.Run(v.name, func(b *testing.B) {
			b.SetBytes(int64(len(r.q) + len(r.scales)*BytesPerFloat))

			for b.Loop() {
				v.fn(o, r, p)
			}
		})
	}
}

// SpecialQ4Blocks change a block of 32 random values into the cases of the Q4 encoders
// (kvq8.h): ties of +m and -m, ties of one sign, zeros, NaN, Inf, tiny values, and values
// that round at a half.
//
// Revisions:
//   - 2027-01-01 23:36: initial creation
//   - 2027-01-01 23:50: the cases as data (SetValues, FillValues)
func SpecialQ4Blocks() []func(x []float32) {
	var (
		nan   = float32(math.NaN())
		inf   = float32(math.Inf(1))
		minus = float32(math.Copysign(0, -1))
		halve = func(x []float32) {
			for i := range x {
				x[i] = float32(i%QE1Sums) - QE4Half
			}

			x[QE1Sums] = Q4Zero
		}
	)

	return []func(x []float32){
		SetValues(),
		SetValues(5, 3, 20, -3),
		SetValues(5, -3, 20, 3),
		SetValues(3, -3, 30, -3),
		SetValues(1, 2, 2, -2, 9, 2),
		FillValues(0, 0),
		FillValues(minus, 0),
		func(x []float32) {
			FillValues(0, 0)(x)
			SetValues(4, minus)(x)
		},
		SetValues(7, nan),
		SetValues(7, -nan),
		SetValues(9, inf),
		SetValues(9, -inf),
		SetValues(0, -5),
		SetValues(31, 4),
		FillValues(0, 0x1p-140),
		halve,
	}
}

// QE4Half is the offset of the values of the rounding case of SpecialQ4Blocks.
//
// Revisions:
//   - 2027-01-01 23:50: initial creation
const (
	QE4Half = 7.5
)

// SetValues gives a change of a block: x[iv[0]] = iv[1], x[iv[2]] = iv[3] ...
//
// Revisions:
//   - 2027-01-01 23:50: initial creation
func SetValues(iv ...float32) func(x []float32) {
	return func(x []float32) {
		for k := 0; k+1 < len(iv); k += 2 {
			x[int(iv[k])] = iv[k+1]
		}
	}
}

// FillValues gives a change of a block: x = v, or x *= by if by is not 0.
//
// Revisions:
//   - 2027-01-01 23:50: initial creation
func FillValues(v, by float32) func(x []float32) {
	return func(x []float32) {
		for i := range x {
			if by != 0 {
				x[i] *= by
			} else {
				x[i] = v
			}
		}
	}
}

// TestEncodeRowQBits checks the Q4 and Q1 encoders of each kernel set (encrq4, encrq1)
// against EncodeRowQ4Go and EncodeRowQ1Go, bit for bit: each block of SpecialQ4Blocks (the
// first 32 values of a Q1 block) in each place of rows of 1 to 4 blocks.
//
// Revisions:
//   - 2027-01-01 23:36: initial creation (TestEncodeRowQ4Bits)
//   - 2027-01-01 23:41: the Q1 encoders
func TestEncodeRowQBits(t *testing.T) {
	t.Parallel()

	for _, k := range AllKernels() {
		for _, kind := range []QKind{QKindQ4, QKindQ1} {
			for _, c := range EncodeCases(kind) {
				CheckEncodeQ(t, k, c)
			}
		}
	}
}

// EncodeCases gives the cases of TestEncodeRowQBits for the kind: each block of
// SpecialQ4Blocks in each place of rows of 1 to 4 blocks (a fixed seed).
//
// Revisions:
//   - 2027-01-01 23:53: initial creation (TestEncodeRowQBits)
func EncodeCases(kind QKind) []EncodeCase {
	var (
		rng   = rand.New(rand.NewPCG(9, 11))
		block = QRowBlock(kind)
		cases []EncodeCase
	)

	for c, special := range SpecialQ4Blocks() {
		for nb := 1; nb <= 4; nb++ {
			for at := range nb {
				var (
					x    = RandomSlice(rng, nb*block)
					what = fmt.Sprintf("case %d, block %d of %d", c, at, nb)
				)

				special(x[at*block : at*block+QBlock4])
				cases = append(cases, EncodeCase{kind, x, what})
			}
		}
	}

	return cases
}

// EncodeCase is a case of TestEncodeRowQBits: the kind, the values and the name.
//
// Revisions:
//   - 2027-01-01 23:50: initial creation
type EncodeCase struct {
	kind QKind
	x    []float32
	what string
}

// CheckEncodeQ is TestEncodeRowQBits for the kernel set k and the case c.
//
// Revisions:
//   - 2027-01-01 23:36: initial creation (CheckEncodeQ4)
//   - 2027-01-01 23:41: Q1
//   - 2027-01-01 23:50: EncodeCase
func CheckEncodeQ(t *testing.T, k *Kernels, c EncodeCase) {
	t.Helper()

	type encoder = func(q []byte, scales, x []float32)

	var (
		nb    = len(c.x) / QRowBlock(c.kind)
		bytes = QRowBytes(c.kind, len(c.x))
		q, qg = make([]byte, bytes), make([]byte, bytes)
		s, sg = make([]float32, nb), make([]float32, nb)
		enc   = map[QKind]encoder{QKindQ4: k.encrq4, QKindQ1: k.encrq1}
		ref   = map[QKind]encoder{QKindQ4: EncodeRowQ4Go, QKindQ1: EncodeRowQ1Go}
	)

	ref[c.kind](qg, sg, c.x)
	enc[c.kind](q, s, c.x)

	for b := range nb {
		if math.Float32bits(s[b]) != math.Float32bits(sg[b]) {
			t.Fatalf("%s %v %s: scale %d %v, want %v", k.name, c.kind, c.what, b, s[b],
				sg[b])
		}
	}

	if slices.Compare(q, qg) != 0 {
		t.Fatalf("%s %v %s: q %x, want %x", k.name, c.kind, c.what, q, qg)
	}
}
