package internal

import (
	"math/rand/v2"
	"slices"
	"strconv"
	"testing"
)

// The sizes of GPT-2 124M for the benchmarks: BenchC channels, BenchH the hidden width of
// the MLP (4*BenchC), BenchT the tokens of one sequence, and BenchHead the size of an
// attention head (the scale of the softmax is 1/sqrt(BenchHead)).
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
const (
	BenchC    = 768
	BenchH    = 3072
	BenchT    = 1024
	BenchHead = 64
)

// BenchText is the size of the text of BenchmarkClassify (1 MiB), BenchBytes the size of
// an int32, and BenchEps the epsilon of the layernorm.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
const (
	BenchText  = 1 << 20
	BenchBytes = 4
	BenchEps   = 1e-5
)

// BenchRng gives the random numbers of a benchmark.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchRng() *rand.Rand {
	return rand.New(rand.NewPCG(3, 4))
}

// BenchmarkAxpy4 measures axpy4 of each kernel set over all rows of a GPT-2 MLP matrix
// (BenchH rows of BenchC values), as the input gradient of the matmul.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchmarkAxpy4(b *testing.B) {
	var (
		rng = BenchRng()
		w   = RandomSlice(rng, BenchH*BenchC)
		dst = make([]float32, BenchC)
		c   = [TileRows]float32{0.1, 0.2, 0.3, 0.4}
	)

	for _, k := range AllKernels() {
		b.Run(k.Name(), func(b *testing.B) {
			b.SetBytes(int64(len(w) * BytesPerFloat))

			for b.Loop() {
				for r := 0; r < BenchH; r += TileRows {
					k.Axpy4(dst, w[r*BenchC:], BenchC, &c)
				}
			}
		})
	}
}

// BenchmarkGer4 measures ger4 of each kernel set over all rows of a GPT-2 MLP matrix, as
// the weight gradient of the matmul.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchmarkGer4(b *testing.B) {
	var (
		rng = BenchRng()
		g   = RandomSlice(rng, BenchH*BenchC)
		x   = RandomSlice(rng, BenchC)
		c   = [TileRows]float32{1e-3, 2e-3, 3e-3, 4e-3}
	)

	for _, k := range AllKernels() {
		b.Run(k.Name(), func(b *testing.B) {
			b.SetBytes(int64(len(g) * BytesPerFloat))

			for b.Loop() {
				for r := 0; r < BenchH; r += TileRows {
					k.Ger4(g[r*BenchC:], BenchC, x, &c)
				}
			}
		})
	}
}

// BenchmarkTile measures the tile kernel of each kernel set for one row of tiles of a
// GPT-2 matmul: BenchC values of k, and the panels of BenchC columns. The bytes are the
// bytes of the packed A and B.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchmarkTile(b *testing.B) {
	rng := BenchRng()

	for _, k := range AllKernels() {
		var (
			rows, width = k.TileRows(), k.TileWidth()
			panels      = BenchC / width
			args        = new(TileArgs)
			a           = RandomSlice(rng, rows*BenchC)
			pb          = RandomSlice(rng, panels*width*BenchC)
			c           = make([]float32, rows*panels*width)
		)

		args.SetA(a, 1, rows)
		args.SetB(pb, width)
		args.SetC(c, panels*width)
		args.SetK(BenchC)
		args.SetPanels(panels)

		b.Run(k.Name(), func(b *testing.B) {
			b.SetBytes(int64((len(a) + len(pb)) * BytesPerFloat))

			for b.Loop() {
				k.Tile(args)
			}
		})
	}
}

// BenchmarkPackRows measures PackRows of each kernel set for A of a GPT-2 matmul (BenchT
// rows of BenchC values).
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchmarkPackRows(b *testing.B) {
	a := RandomSlice(BenchRng(), BenchT*BenchC)

	for _, k := range AllKernels() {
		var (
			rows = k.TileRows()
			ap   = make([]float32, rows*BenchC)
		)

		b.Run(k.Name(), func(b *testing.B) {
			b.SetBytes(int64(len(a) * BytesPerFloat))

			for b.Loop() {
				for r := 0; r+rows <= BenchT; r += rows {
					k.PackRows(ap, a[r*BenchC:], BenchC, BenchC)
				}
			}
		})
	}
}

// BenchmarkPackPanel measures PackPanel of each kernel set for B of a GPT-2 MLP matmul
// with the columns of a row next to each other (BenchC rows of BenchH columns).
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchmarkPackPanel(b *testing.B) {
	pb := RandomSlice(BenchRng(), BenchC*BenchH)

	for _, k := range AllKernels() {
		var (
			width = k.TileWidth()
			panel = make([]float32, width*BenchC)
		)

		b.Run(k.Name(), func(b *testing.B) {
			b.SetBytes(int64(len(pb) * BytesPerFloat))

			for b.Loop() {
				for j := 0; j+width <= BenchH; j += width {
					k.PackPanel(panel, pb[j:], BenchH, BenchC)
				}
			}
		})
	}
}

// BenchmarkPackColumns measures PackColumns of each kernel set for B of a GPT-2 MLP
// matmul with the k values of a column next to each other (BenchH columns of BenchC
// values: the weights of the forward pass).
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchmarkPackColumns(b *testing.B) {
	pb := RandomSlice(BenchRng(), BenchH*BenchC)

	for _, k := range AllKernels() {
		var (
			width = k.TileWidth()
			panel = make([]float32, width*BenchC)
		)

		b.Run(k.Name(), func(b *testing.B) {
			b.SetBytes(int64(len(pb) * BytesPerFloat))

			for b.Loop() {
				for j := 0; j+width <= BenchH; j += width {
					k.PackColumns(panel, pb[j*BenchC:], BenchC, BenchC)
				}
			}
		})
	}
}

// BenchmarkGeluForward measures the GELU of each kernel set for the MLP activations of
// one GPT-2 sequence (BenchT x BenchH).
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchmarkGeluForward(b *testing.B) {
	var (
		inp = RandomSlice(BenchRng(), BenchT*BenchH)
		out = make([]float32, len(inp))
	)

	for _, k := range AllKernels() {
		b.Run(k.Name(), func(b *testing.B) {
			b.SetBytes(int64(len(inp) * BytesPerFloat))

			for b.Loop() {
				k.GeluForward(out, inp)
			}
		})
	}
}

// BenchmarkGeluBackward measures the GELU gradient of each kernel set for the MLP
// activations of one GPT-2 sequence.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchmarkGeluBackward(b *testing.B) {
	var (
		rng  = BenchRng()
		inp  = RandomSlice(rng, BenchT*BenchH)
		dout = RandomSlice(rng, len(inp))
		dinp = make([]float32, len(inp))
	)

	for _, k := range AllKernels() {
		b.Run(k.Name(), func(b *testing.B) {
			b.SetBytes(int64(len(inp) * BytesPerFloat))

			for b.Loop() {
				k.GeluBackward(dinp, inp, dout)
			}
		})
	}
}

// BenchmarkAdamW measures the AdamW step of each kernel set for the parameters of a
// GPT-2 MLP matrix (BenchH x BenchC); the bytes are the bytes of the parameters.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchmarkAdamW(b *testing.B) {
	s := NewAdamState(BenchRng(), BenchH*BenchC)

	for _, k := range AllKernels() {
		b.Run(k.Name(), func(b *testing.B) {
			var a AdamArgs

			a.SetBetas(TestBeta1, TestBeta2, TestAdamEp, 1)
			a.SetRate(TestLR, TestDecay)
			a.SetTensors(s.f32[0], s.f32[1], s.f32[2], s.f32[3])
			b.SetBytes(int64(len(s.f32[0]) * BytesPerFloat))

			for b.Loop() {
				k.AdamW(&a)
			}
		})
	}
}

// BenchmarkSoftmaxGrad measures the gradient of the softmax of each kernel set for the
// attention weights of one GPT-2 head (BenchT rows of BenchT).
//
// Revisions:
//   - 2026-12-24 07:15: initial creation
func BenchmarkSoftmaxGrad(b *testing.B) {
	var (
		p     = RandomSlice(BenchRng(), BenchT*BenchT)
		dp    = RandomSlice(BenchRng(), BenchT*BenchT)
		scale = float32(1) / BenchHead
	)

	for _, k := range AllKernels() {
		b.Run(k.Name(), func(b *testing.B) {
			b.SetBytes(int64(len(p) * BytesPerFloat))

			for b.Loop() {
				for r := 0; r < len(p); r += BenchT {
					k.SoftmaxGrad(dp[r:r+BenchT], p[r:r+BenchT], scale)
				}
			}
		})
	}
}

// BenchmarkExpScores measures ExpScores of each kernel set for the logits of the GPT-2
// vocabulary (50,257 values, temperature 0.8): the probabilities of all tokens of
// Sampler.Draw with top k 0.
//
// Revisions:
//   - 2026-12-24 12:30: initial creation
func BenchmarkExpScores(b *testing.B) {
	const vocab, temp = 50257, 0.8

	var (
		l   = RandomSlice(BenchRng(), vocab)
		p   = make([]float64, vocab)
		top = float64(slices.Max(l)) / temp
	)

	for _, k := range AllKernels() {
		b.Run(k.Name(), func(b *testing.B) {
			b.SetBytes(int64(len(l) * BytesPerFloat))

			for b.Loop() {
				k.ExpScores(p, l, temp, top)
			}
		})
	}
}

// BenchmarkExpSum measures the softmax exp of each kernel set for the attention scores of
// one GPT-2 head (BenchT rows of BenchT). The maximum is 1 and the values are at most 1,
// before and after the exp, so that each loop uses the same kind of values.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchmarkExpSum(b *testing.B) {
	var (
		x     = RandomSlice(BenchRng(), BenchT*BenchT)
		scale = float32(1) / BenchHead
	)

	for _, k := range AllKernels() {
		b.Run(k.Name(), func(b *testing.B) {
			b.SetBytes(int64(len(x) * BytesPerFloat))

			for b.Loop() {
				for r := 0; r < len(x); r += BenchT {
					k.ExpSum(x[r:r+BenchT], 1, scale)
				}
			}
		})
	}
}

// BenchmarkNormForward measures the layernorm of each kernel set for the rows of one
// GPT-2 sequence (BenchT rows of BenchC), with a bias.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchmarkNormForward(b *testing.B) {
	var (
		rng  = BenchRng()
		x    = RandomSlice(rng, BenchT*BenchC)
		w    = RandomSlice(rng, BenchC)
		bias = RandomSlice(rng, BenchC)
		out  = make([]float32, BenchC)
	)

	for _, k := range AllKernels() {
		b.Run(k.Name(), func(b *testing.B) {
			a := new(NormArgs)

			b.SetBytes(int64(len(x) * BytesPerFloat))

			for b.Loop() {
				for r := 0; r < len(x); r += BenchC {
					a.SetRow(x[r:r+BenchC], w)
					a.SetForward(out, bias, BenchEps)
					k.NormForward(a)
				}
			}
		})
	}
}

// BenchmarkNormBackward measures the layernorm gradient of each kernel set for the rows of
// one GPT-2 sequence, after the forward pass of each row.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchmarkNormBackward(b *testing.B) {
	var (
		rng  = BenchRng()
		x    = RandomSlice(rng, BenchT*BenchC)
		w    = RandomSlice(rng, BenchC)
		out  = make([]float32, BenchC)
		dout = RandomSlice(rng, BenchC)
		dinp = make([]float32, BenchC)
		dw   = make([]float32, BenchC)
		db   = make([]float32, BenchC)
	)

	for _, k := range AllKernels() {
		args := make([]*NormArgs, BenchT)
		for r := range args {
			args[r] = new(NormArgs)
			args[r].SetRow(x[r*BenchC:(r+1)*BenchC], w)
			args[r].SetForward(out, nil, BenchEps)
			k.NormForward(args[r])
			args[r].SetBackward(dinp, dout, dw, db)
		}

		b.Run(k.Name(), func(b *testing.B) {
			b.SetBytes(int64(len(x) * BytesPerFloat))

			for b.Loop() {
				for _, a := range args {
					k.NormBackward(a)
				}
			}
		})
	}
}

// BenchmarkClassify measures the byte classes of each kernel set for 1 MiB of text with
// letters, digits, spaces and punctuation.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchmarkClassify(b *testing.B) {
	var (
		rng   = BenchRng()
		chars = "abcdefghij KLMNOP 0123 ,.!?\n\té"
		text  = make([]byte, BenchText)
		masks = make([]ByteMasks, BenchText/TextBlock)
	)

	for i := range text {
		text[i] = chars[rng.IntN(len(chars))]
	}

	s := string(text)

	for _, k := range AllKernels() {
		b.Run(k.Name(), func(b *testing.B) {
			b.SetBytes(BenchText)

			for b.Loop() {
				k.Classify(masks, s)
			}
		})
	}
}

// BenchmarkMinIndex measures MinIndex of each kernel set for the ranks of the pairs of a
// short word (16) and a long piece of text (1,024), as the BPE encoder uses it.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
func BenchmarkMinIndex(b *testing.B) {
	rng := BenchRng()

	for _, n := range []int{16, BenchT} {
		x := make([]int32, n)
		for i := range x {
			x[i] = rng.Int32N(1 << 16)
		}

		for _, k := range AllKernels() {
			b.Run(k.Name()+"/"+strconv.Itoa(n), func(b *testing.B) {
				b.SetBytes(int64(n * BenchBytes))

				for b.Loop() {
					_ = k.MinIndex(x)
				}
			})
		}
	}
}

// BenchmarkDotRow measures QMatrix.DotRow (the pure-Go dot of one quantized row, for the
// edge columns of the matmul) over all rows of a GPT-2 MLP matrix, for each kind.
//
// Revisions:
//   - 2026-12-19 21:41: initial creation
//   - 2026-12-22 13:32: 8-bit activations with integer dot products (--int8)
//   - 2026-12-25 00:30: QVector.Set and SetPart with a kernel set
func BenchmarkDotRow(b *testing.B) {
	var (
		rng = BenchRng()
		w   = RandomSlice(rng, BenchH*BenchC)
		x   = RandomSlice(rng, BenchC)
	)

	for _, kind := range QKinds() {
		m, err := Quantize(kind, w, BenchH, BenchC)
		if err != nil {
			b.Fatal(err)
		}

		b.Run(kind.String(), func(b *testing.B) {
			b.SetBytes(int64(m.Bytes()))

			for b.Loop() {
				for r := range BenchH {
					_ = m.DotRow(r, x)
				}
			}
		})

		if !kind.IntDot() {
			continue
		}

		b.Run(kind.String()+"int", func(b *testing.B) {
			var v QVector

			v.Set(GoKernels(), x)
			b.SetBytes(int64(m.Bytes()))

			for b.Loop() {
				for r := range BenchH {
					_ = m.DotRowInt(r, v)
				}
			}
		})
	}
}
