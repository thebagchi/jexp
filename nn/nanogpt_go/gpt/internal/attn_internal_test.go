package internal

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
)

// AttnTol is the largest difference between the float32 attention and the float64
// reference, relative to the largest value of each tensor.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	AttnTol = 1e-5
)

// AttnRef is the attention of one shape in float64: the output, the weights and the
// gradient of qkv for the gradient dout of the output.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type AttnRef struct {
	out, att, dqkv []float64
}

// NewAttnRef calculates the attention of d with the plain formulas.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NewAttnRef(d Dims, qkv, dout []float32) AttnRef {
	ref := AttnRef{
		out:  make([]float64, d.b*d.t*d.c),
		att:  make([]float64, d.b*d.nh*d.t*d.t),
		dqkv: make([]float64, len(qkv)),
	}

	for b := range d.b {
		for h := range d.nh {
			ref.Head(d, d.HeadOf(b, h), qkv, dout)
		}
	}

	return ref
}

// Head calculates one head of the reference.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func (ref AttnRef) Head(d Dims, hd AttnHead, qkv, dout []float32) {
	hs, s3 := d.c/d.nh, QkvParts*d.c

	var (
		sc = 1 / math.Sqrt(float64(hs))
		at = func(start, i, stride, x int) float64 {
			return float64(qkv[start+i*stride+x])
		}
		p  = ref.att[hd.a : hd.a+d.t*d.t]
		ds = make([]float64, d.t*d.t)
	)

	for i := range d.t {
		var (
			row  = p[i*d.t : i*d.t+i+1]
			maxv = math.Inf(-1)
		)

		for j := range row {
			for x := range hs {
				row[j] += at(hd.q, i, s3, x) * at(hd.k, j, s3, x) * sc
			}

			maxv = max(maxv, row[j])
		}

		var sum float64

		for j := range row {
			row[j] = math.Exp(row[j] - maxv)
			sum += row[j]
		}

		var dot float64

		for j := range row {
			row[j] /= sum

			for x := range hs {
				gv := float64(dout[hd.o+i*d.c+x])
				ref.out[hd.o+i*d.c+x] += row[j] * at(hd.v, j, s3, x)
				ref.dqkv[hd.v+j*s3+x] += row[j] * gv
				ds[i*d.t+j] += gv * at(hd.v, j, s3, x)
			}

			dot += row[j] * ds[i*d.t+j]
		}

		for j := range row {
			g := row[j] * (ds[i*d.t+j] - dot) * sc
			for x := range hs {
				ref.dqkv[hd.q+i*s3+x] += g * at(hd.k, j, s3, x)
				ref.dqkv[hd.k+j*s3+x] += g * at(hd.q, i, s3, x)
			}
		}
	}
}

// MaxRelDiff gives the largest difference between got and want, relative to the
// largest |want|.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func MaxRelDiff(got []float32, want []float64) float64 {
	var diff, scale float64

	for i, w := range want {
		diff = max(diff, math.Abs(float64(got[i])-w))
		scale = max(scale, math.Abs(w))
	}

	return diff / max(scale, 1e-30)
}

// ExpectClose reports an error if MaxRelDiff(got, want) is more than AttnTol.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ExpectClose(t *testing.T, label string, got []float32, want []float64) {
	t.Helper()

	if e := MaxRelDiff(got, want); e > AttnTol {
		t.Errorf("%s: relative difference %.2e", label, e)
	}
}

// TestAttention compares the attention of each kernel set with the float64 reference,
// for T below, at and above AttnBlock (the blocks of the causal mask) and 2 heads.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func TestAttention(t *testing.T) {
	t.Parallel()

	rng := rand.New(rand.NewPCG(5, 6))

	for _, k := range algo.AllKernels() {
		for _, seqLen := range []int{1, 5, AttnBlock, AttnBlock + 1, 150} {
			pool := NewPool(3, k)
			t.Cleanup(pool.team.Stop)

			var (
				d    = Dims{pool: pool, b: 2, t: seqLen, c: 24, nh: 2}
				qkv  = make([]float32, d.b*d.t*QkvParts*d.c)
				dout = make([]float32, d.b*d.t*d.c)
			)

			for i := range qkv {
				qkv[i] = rng.Float32()*4 - 2
			}

			for i := range dout {
				dout[i] = rng.Float32()*2 - 1
			}

			var (
				out  = make([]float32, len(dout))
				att  = make([]float32, d.b*d.nh*d.t*d.t)
				dqkv = make([]float32, len(qkv))
			)

			d.AttentionForward(out, att, qkv)
			d.AttentionBackward(GradIO{dinp: dqkv, dout: dout}, qkv, att)

			var (
				ref   = NewAttnRef(d, qkv, dout)
				label = fmt.Sprintf("%s T=%d", k.Name(), seqLen)
			)
			ExpectClose(t, label+" out", out, ref.out)
			ExpectClose(t, label+" att", att, ref.att)
			ExpectClose(t, label+" dqkv", dqkv, ref.dqkv)
		}
	}
}
