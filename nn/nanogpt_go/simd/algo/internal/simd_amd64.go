//go:build amd64 && !purego

package internal

// The amd64 kernel sets: avx2 (AVX2 and FMA, 8 floats in a register) and avx512 (AVX-512
// with VNNI, 16 floats in a register; the kernels that it does not have are those of
// avx2) if the CPU and the operating system support them, and sse (SSE, 4 floats in a
// register; all amd64 CPUs have SSE2). The assembly code is in simd_amd64.s, and the
// lane kernels in <name>_<set>_amd64.s.

// CPUID bits: leaf 1 ECX, leaf 7 EBX, and the XCR0 bits for the SSE and AVX state.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-26 05:00: F16C
const (
	CpuidF16C    = 1 << 29
	CpuidFMA     = 1 << 12
	CpuidOSXSAVE = 1 << 27
	CpuidAVX     = 1 << 28
	CpuidAVX2    = 1 << 5
	Xcr0SSEAVX   = 1<<1 | 1<<2
	LeafFeatures = 1
	LeafExtended = 7
)

// CPUID bits of the avx512 set: leaf 7 EBX (AVX512F, DQ, BW and VL), leaf 7 ECX
// (AVX512VNNI), and the XCR0 bits for the AVX-512 state (the mask registers and the 512-bit
// registers).
//
// Revisions:
//   - 2026-12-25 12:30: initial creation
const (
	CpuidAVX512     = 1<<16 | 1<<17 | 1<<30 | 1<<31
	CpuidAVX512VNNI = 1 << 11
	Xcr0AVX512      = 1<<5 | 1<<6 | 1<<7
)

// SseAccs is the number of floats that dot4SSE writes: 4 rows, 4 lanes.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	SseAccs = TileRows * TileRows
)

// Cpuid runs the CPUID instruction.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//
//go:noescape
func Cpuid(leaf, sub uint32) (eax, ebx, ecx, edx uint32)

// CpuRegs are the registers that CPUID gives.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type CpuRegs struct {
	eax, ebx, ecx, edx uint32
}

// CpuidRegs runs CPUID for a leaf (sub-leaf 0).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func CpuidRegs(leaf uint32) CpuRegs {
	var r CpuRegs

	r.eax, r.ebx, r.ecx, r.edx = Cpuid(leaf, 0)

	return r
}

// Xgetbv reads the XCR0 register.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//
//go:noescape
func Xgetbv() (eax, edx uint32)

// Dot4AVX2Asm is the assembly part of Dot4AVX2: the first len(w) floats, a multiple
// of 8. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//
//go:noescape
func Dot4AVX2Asm(x []float32, stride int, w []float32, sums *[TileRows]float32)

// Axpy4AVX2Asm is the assembly part of Axpy4AVX2: the first len(dst) floats, a multiple of
// 8. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//
//go:noescape
func Axpy4AVX2Asm(dst, w []float32, stride int, c *[TileRows]float32)

// Ger4AVX2Asm is the assembly part of Ger4AVX2: the first len(x) floats, a multiple of
// 8. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//
//go:noescape
func Ger4AVX2Asm(g []float32, stride int, x []float32, c *[TileRows]float32)

// Dot4SSEAsm is the assembly part of Dot4SSE: the first len(w) floats, a multiple of
// 8. It writes the 4 lane sums of each row to acc; the caller adds them.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//
//go:noescape
func Dot4SSEAsm(x []float32, stride int, w []float32, acc *[SseAccs]float32)

// Axpy4SSEAsm is the assembly part of Axpy4SSE: the first len(dst) floats, a multiple of
// 8. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//
//go:noescape
func Axpy4SSEAsm(dst, w []float32, stride int, c *[TileRows]float32)

// Ger4SSEAsm is the assembly part of Ger4SSE: the first len(x) floats, a multiple of
// 8. The caller checks the bounds.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//
//go:noescape
func Ger4SSEAsm(g []float32, stride int, x []float32, c *[TileRows]float32)

// TileAVX2Asm is the tile kernel of TileAVX2 (gemm.go); the caller checks the bounds.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//
//go:noescape
func TileAVX2Asm(t *TileArgs)

// TileSSEAsm is the tile kernel of TileSSE (gemm.go); the caller checks the bounds.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//
//go:noescape
func TileSSEAsm(t *TileArgs)

// SimdKernels gives avx2 and avx512 (if the CPU has them) and sse. avx512 comes after
// avx2: it is tested with an emulator, and it is the default only when it is measured
// faster on a CPU with AVX-512.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-22 13:32: 8-bit activations with integer dot products (--int8)
//   - 2026-12-22 14:10: integer dot products for Q1_0, and an --int8 table
//   - 2026-12-22 17:55: decode quantized rows once for prompts (NEON decode kernels)
//   - 2026-12-25 12:30: the avx512 set
func SimdKernels() []*Kernels {
	if HasAVX512() {
		return []*Kernels{AVX2Kernels(), AVX512Kernels(), SSEKernels()}
	}

	if HasAVX2FMA() {
		return []*Kernels{AVX2Kernels(), SSEKernels()}
	}

	return []*Kernels{SSEKernels()}
}

// AVX512Kernels gives the kernel set avx512 (AVX-512 F, DQ, BW, VL and VNNI): the kernels of
// avx2 with the lane kernels of AVX-512 (16 lanes; the integer dot4 kernels with
// VPDPBUSD).
//
// Revisions:
//   - 2026-12-25 12:30: initial creation
//   - 2026-12-25 13:00: the decode kernels with AVX-512 (decode.h)
//   - 2026-12-25 13:30: the layernorm kernels with AVX-512 (layernorm.h)
//   - 2026-12-25 14:00: the SoftmaxGrad kernel with AVX-512 (softgrad.h)
//   - 2026-12-25 14:30: the ExpScores kernel with AVX-512 (expscores.h)
//   - 2026-12-25 15:00: the PackColumns kernel with AVX-512 (packcols.h)
//   - 2026-12-26 05:00: the float16 kernels of the KV cache with AVX-512 (half.h)
//   - 2026-12-27 00:30: the float16 kernels of all rows of a head
//   - 2026-12-30 18:31: the float16 and bfloat16 decoders of files
//   - 2026-12-30 18:32: the NarrowU16 kernel of the token files
//   - 2026-12-30 18:52: the float32 decoder and the transpose of files
//   - 2026-12-30 21:30: the float32 encoder of files
//   - 2027-01-01 21:59: the Q4 and Q1 rows of the KV cache
//   - 2027-01-01 23:36: the Q4 encoder of the KV cache
//   - 2027-01-01 23:41: the Q1 encoder of the KV cache
func AVX512Kernels() *Kernels {
	k := AVX2Kernels()
	k.name = "avx512"
	k.geluForward = GeluForwardAVX512
	k.geluBackward = GeluBackwardAVX512
	k.adamW = AdamWAVX512
	k.encodeBlocks = EncodeBlocksAVX512
	k.expSum = ExpSumAVX512
	k.classify = ClassifyAVX512
	k.minIndex = MinIndexAVX512
	k.dot4i8 = Dot4IntQ8AVX512Asm
	k.dot4i4 = Dot4IntQ4AVX512Asm
	k.dot4i1 = Dot4IntQ1AVX512Asm
	k.dot4p4 = Dot4IntQ4PackedAVX512Asm
	k.dot4p8 = Dot4IntQ8PackedAVX512Asm
	k.dotrh = DotRowsHalfAVX512
	k.axpyrh = AxpyRowsHalfAVX512
	k.encodeh = EncodeHalfAVX512
	k.decodeh = DecodeHalfAVX512
	k.decodeb = DecodeBF16AVX512
	k.decodef = DecodeFloat32AVX512
	k.encodef = EncodeFloat32AVX512
	k.axpyrq8 = AxpyRowsQ8AVX512
	k.axpyrq4 = AxpyRowsQ4AVX512
	k.axpyrq1 = AxpyRowsQ1AVX512
	k.dot4r1 = Dot4RowsQ1AVX512Asm
	k.encrq4 = AsmEncodeQ4(EncodeRowQ4AVX512Asm)
	k.encrq1 = AsmEncodeQ1(EncodeRowQ1AVX512Asm)
	k.decode8 = DecodeQ8AVX512
	k.decode4 = DecodeQ4AVX512
	k.decode1 = DecodeQ1AVX512
	k.normForward = NormForwardAVX512
	k.normBackward = NormBackwardAVX512
	k.softmaxGrad = SoftmaxGradAVX512
	k.expScores = ExpScoresAVX512
	k.packColumns = PackColumnsAVX512
	k.narrowU16 = NarrowU16AVX512

	return k
}

// AVX2Kernels gives the kernel set avx2 (AVX2 and FMA).
//
// Revisions:
//   - 2026-12-22 17:55: initial creation
//   - 2026-12-23 22:08: packed Q4 rows for the integer dot products
//   - 2026-12-24 07:15: packed Q8 rows for the integer dot products
//   - 2026-12-24 07:15: the SoftmaxGrad kernel (ScoreGrads of the attention backward)
//   - 2026-12-24 12:30: the ExpScores kernel (Sampler.Draw for all tokens)
//   - 2026-12-24 14:30: the ExpSum kernel with AVX2 and SSE (expsum.h)
//   - 2026-12-25 00:30: the EncodeBlocks kernel (Go; QVector.SetPart)
//   - 2026-12-25 10:00: the integer dot4 kernels with AVX2 (qdot.h)
//   - 2026-12-25 12:00: the EncodeBlocks kernel with AVX2 (qencode.h)
//   - 2026-12-25 13:00: the decode kernels with AVX2 (decode.h)
//   - 2026-12-25 13:30: the layernorm kernels with AVX2 (layernorm.h)
//   - 2026-12-25 14:00: the SoftmaxGrad kernel with AVX2 (softgrad.h)
//   - 2026-12-25 14:30: the ExpScores kernel with AVX2 (expscores.h)
//   - 2026-12-25 15:00: the PackColumns kernel with AVX2 (packcols.h)
//   - 2026-12-25 21:00: readsA as a bool
//   - 2026-12-26 05:00: the float16 kernels of the KV cache (half_avx2_amd64.s)
//   - 2026-12-27 00:30: the float16 kernels of all rows of a head
//   - 2026-12-30 18:31: the float16 and bfloat16 decoders of files
//   - 2026-12-30 18:32: the NarrowU16 kernel of the token files
//   - 2026-12-30 18:52: the float32 decoder and the transpose of files
//   - 2026-12-30 21:30: the float32 encoder of files
//   - 2027-01-01 21:59: the Q4 and Q1 rows of the KV cache
//   - 2027-01-01 23:36: the Q4 encoder of the KV cache
//   - 2027-01-01 23:41: the Q1 encoder of the KV cache
func AVX2Kernels() *Kernels {
	return &Kernels{
		name:         "avx2",
		dot4:         Dot4AVX2,
		axpy4:        Axpy4AVX2,
		ger4:         Ger4AVX2,
		tile:         TileAVX2,
		tileRows:     TileRows,
		tileWidth:    TileWidthWide,
		narrow:       TileAVX2,
		narrowWidth:  TileWidthWide,
		readsA:       true,
		packRows:     PackRowsGo,
		packPanel:    PackPanelGo,
		packColumns:  PackColumnsAVX2,
		directB:      true,
		geluForward:  GeluForwardAVX2,
		geluBackward: GeluBackwardAVX2,
		adamW:        AdamWAVX2,
		encodeBlocks: EncodeBlocksAVX2,
		expSum:       ExpSumAVX2,
		expScores:    ExpScoresAVX2,
		softmaxGrad:  SoftmaxGradAVX2,
		normForward:  NormForwardAVX2,
		normBackward: NormBackwardAVX2,
		classify:     ClassifyAVX2,
		minIndex:     MinIndexAVX2,
		dot4q8:       Dot4Q8AVX2,
		dot4q4:       Dot4Q4AVX2,
		dot4q1:       Dot4Q1AVX2,
		dot4i8:       Dot4IntQ8AVX2Asm,
		dot4i4:       Dot4IntQ4AVX2Asm,
		dot4i1:       Dot4IntQ1AVX2Asm,
		dot4p4:       Dot4IntQ4PackedAVX2Asm,
		dot4p8:       Dot4IntQ8PackedAVX2Asm,
		decode8:      DecodeQ8AVX2,
		decode4:      DecodeQ4AVX2,
		decode1:      DecodeQ1AVX2,
		dotrh:        DotRowsHalfAVX2,
		axpyrh:       AxpyRowsHalfAVX2,
		encodeh:      EncodeHalfAVX2,
		halfRows:     true,
		decodeh:      DecodeHalfAVX2,
		decodeb:      DecodeBF16AVX2,
		decodef:      DecodeFloat32AVX2,
		encodef:      EncodeFloat32AVX2,
		transpose:    TransposeAVX2,
		axpyrq8:      AxpyRowsQ8AVX2,
		axpyrq4:      AxpyRowsQ4AVX2,
		axpyrq1:      AxpyRowsQ1AVX2,
		dot4r1:       Dot4RowsQ1AVX2Asm,
		encrq4:       AsmEncodeQ4(EncodeRowQ4AVX2Asm),
		encrq1:       AsmEncodeQ1(EncodeRowQ1AVX2Asm),
		narrowU16:    NarrowU16AVX2,
	}
}

// SSEKernels gives the kernel set sse (SSE2).
//
// Revisions:
//   - 2026-12-22 17:55: initial creation
//   - 2026-12-23 22:08: packed Q4 rows for the integer dot products
//   - 2026-12-24 07:15: packed Q8 rows for the integer dot products
//   - 2026-12-24 07:15: the SoftmaxGrad kernel (ScoreGrads of the attention backward)
//   - 2026-12-24 12:30: the ExpScores kernel (Sampler.Draw for all tokens)
//   - 2026-12-24 14:30: the ExpSum kernel with AVX2 and SSE (expsum.h)
//   - 2026-12-25 00:30: the EncodeBlocks kernel (Go; QVector.SetPart)
//   - 2026-12-25 10:00: the integer dot4 kernels with SSE2 (qdot.h)
//   - 2026-12-25 12:00: the EncodeBlocks kernel with SSE2 (qencode.h)
//   - 2026-12-25 13:00: the decode kernels with SSE2 (decode.h)
//   - 2026-12-25 13:30: the layernorm kernels with SSE2 (layernorm.h)
//   - 2026-12-25 14:00: the SoftmaxGrad kernel with SSE2 (softgrad.h)
//   - 2026-12-25 14:30: the ExpScores kernel with SSE2 on CPUs without FMA (expscores.h)
//   - 2026-12-25 15:00: the PackColumns kernel with SSE2 (packcols.h)
//   - 2026-12-25 21:00: readsA as a bool
//   - 2026-12-26 05:00: the float16 kernels of the KV cache (half_sse_amd64.s)
//   - 2026-12-27 00:30: the float16 kernels of all rows of a head
//   - 2026-12-30 18:31: the float16 and bfloat16 decoders of files
//   - 2026-12-30 18:32: the NarrowU16 kernel of the token files
//   - 2026-12-30 18:52: the float32 decoder and the transpose of files
//   - 2026-12-30 21:30: the float32 encoder of files
//   - 2027-01-01 21:59: the Q4 and Q1 rows of the KV cache
//   - 2027-01-01 23:36: the Q4 encoder of the KV cache
//   - 2027-01-01 23:41: the Q1 encoder of the KV cache
func SSEKernels() *Kernels {
	return &Kernels{
		name:         "sse",
		dot4:         Dot4SSE,
		axpy4:        Axpy4SSE,
		ger4:         Ger4SSE,
		tile:         TileSSE,
		tileRows:     TileRows,
		tileWidth:    TileWidthGo,
		narrow:       TileSSE,
		narrowWidth:  TileWidthGo,
		readsA:       true,
		packRows:     PackRowsGo,
		packPanel:    PackPanelGo,
		packColumns:  PackColumnsSSE,
		directB:      true,
		geluForward:  GeluForwardSSE,
		geluBackward: GeluBackwardSSE,
		adamW:        AdamWSSE,
		encodeBlocks: EncodeBlocksSSE,
		expSum:       ExpSumSSE,
		expScores:    SSEExpScores(),
		softmaxGrad:  SoftmaxGradSSE,
		normForward:  NormForwardSSE,
		normBackward: NormBackwardSSE,
		classify:     ClassifySSE,
		minIndex:     MinIndexSSE,
		dot4q8:       Dot4Q8Go,
		dot4q4:       Dot4Q4Go,
		dot4q1:       Dot4Q1Go,
		dot4i8:       Dot4IntQ8SSEAsm,
		dot4i4:       Dot4IntQ4SSEAsm,
		dot4i1:       Dot4IntQ1SSEAsm,
		dot4p4:       Dot4IntQ4PackedSSEAsm,
		dot4p8:       Dot4IntQ8PackedSSEAsm,
		decode8:      DecodeQ8SSE,
		decode4:      DecodeQ4SSE,
		decode1:      DecodeQ1SSE,
		dotrh:        DotRowsHalfSSE,
		axpyrh:       AxpyRowsHalfSSE,
		encodeh:      EncodeHalfSSE,
		halfRows:     true,
		decodeh:      DecodeHalfSSE,
		decodeb:      DecodeBF16SSE,
		decodef:      DecodeFloat32SSE,
		encodef:      EncodeFloat32SSE,
		transpose:    TransposeSSE,
		axpyrq8:      AxpyRowsQ8SSE,
		axpyrq4:      AxpyRowsQ4SSE,
		axpyrq1:      AxpyRowsQ1SSE,
		dot4r1:       Dot4RowsQ1SSEAsm,
		encrq4:       AsmEncodeQ4(EncodeRowQ4SSEAsm),
		encrq1:       AsmEncodeQ1(EncodeRowQ1SSEAsm),
		narrowU16:    NarrowU16SSE,
	}
}

// HasAVX2FMA tells if the CPU has AVX2, FMA and F16C (the float16 conversions; all CPUs
// with AVX2 have it) and the operating system saves the AVX registers.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-25 14:30: the check of AVX and FMA is HasAVXFMA
//   - 2026-12-26 05:00: F16C
func HasAVX2FMA() bool {
	if CpuidRegs(0).eax < LeafExtended || !HasAVXFMA() {
		return false
	}

	if CpuidRegs(LeafFeatures).ecx&CpuidF16C == 0 {
		return false
	}

	return CpuidRegs(LeafExtended).ebx&CpuidAVX2 != 0
}

// HasAVXFMA tells if the CPU has AVX and FMA and the operating system saves the AVX
// registers: the check of math.Exp of Go (useFMA) for its path with FMA.
//
// Revisions:
//   - 2026-12-25 14:30: initial creation
func HasAVXFMA() bool {
	ecx := CpuidRegs(LeafFeatures).ecx
	if ecx&(CpuidFMA|CpuidOSXSAVE|CpuidAVX) != CpuidFMA|CpuidOSXSAVE|CpuidAVX {
		return false
	}

	xcr0, _ := Xgetbv()

	return xcr0&Xcr0SSEAVX == Xcr0SSEAVX
}

// SSEExpScores gives the ExpScores kernel of the sse set: ExpScoresSSE on CPUs without AVX
// and FMA (there math.Exp takes its path without FMA, as ExpScoresSSE), else ExpScoresGo.
//
// Revisions:
//   - 2026-12-25 14:30: initial creation
func SSEExpScores() func(p []float64, l []float32, temp, top float64) float64 {
	if HasAVXFMA() {
		return ExpScoresGo
	}

	return ExpScoresSSE
}

// HasAVX512 tells if the CPU has the AVX-512 parts of the avx512 set (F, DQ, BW, VL and
// VNNI), with AVX2 and FMA, and the operating system saves the AVX-512 registers.
//
// Revisions:
//   - 2026-12-25 12:30: initial creation
func HasAVX512() bool {
	if !HasAVX2FMA() {
		return false
	}

	if xcr0, _ := Xgetbv(); xcr0&Xcr0AVX512 != Xcr0AVX512 {
		return false
	}

	ext := CpuidRegs(LeafExtended)

	return ext.ebx&CpuidAVX512 == CpuidAVX512 && ext.ecx&CpuidAVX512VNNI != 0
}

// Dot4AVX2 is dot4 with AVX2 and FMA.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func Dot4AVX2(x []float32, stride int, w []float32, sums *[TileRows]float32) {
	var (
		n  = len(w)
		n8 = n &^ (SimdBlock - 1)
	)
	CheckRows(x, stride, n)

	*sums = [TileRows]float32{}
	if n8 > 0 {
		Dot4AVX2Asm(x, stride, w[:n8], sums)
	}

	Dot4Add(x[n8:], stride, w[n8:], sums)
}

// Axpy4AVX2 is axpy4 with AVX2 and FMA.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func Axpy4AVX2(dst, w []float32, stride int, c *[TileRows]float32) {
	var (
		n  = len(dst)
		n8 = n &^ (SimdBlock - 1)
	)
	CheckRows(w, stride, n)

	if n8 > 0 {
		Axpy4AVX2Asm(dst[:n8], w, stride, c)
	}

	Axpy4Go(dst[n8:], w[n8:], stride, c)
}

// Ger4AVX2 is ger4 with AVX2 and FMA.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func Ger4AVX2(g []float32, stride int, x []float32, c *[TileRows]float32) {
	var (
		n  = len(x)
		n8 = n &^ (SimdBlock - 1)
	)
	CheckRows(g, stride, n)

	if n8 > 0 {
		Ger4AVX2Asm(g, stride, x[:n8], c)
	}

	Ger4Go(g[n8:], stride, x[n8:], c)
}

// Dot4SSE is dot4 with SSE.
//
// Benchmark: BenchmarkDot4Q (f32).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func Dot4SSE(x []float32, stride int, w []float32, sums *[TileRows]float32) {
	var (
		n  = len(w)
		n8 = n &^ (SimdBlock - 1)
	)
	CheckRows(x, stride, n)

	*sums = [TileRows]float32{}

	if n8 > 0 {
		var acc [SseAccs]float32
		Dot4SSEAsm(x, stride, w[:n8], &acc)

		for k := range TileRows {
			lanes := acc[k*TileRows : (k+1)*TileRows]
			sums[k] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3])
		}
	}

	Dot4Add(x[n8:], stride, w[n8:], sums)
}

// Axpy4SSE is axpy4 with SSE.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func Axpy4SSE(dst, w []float32, stride int, c *[TileRows]float32) {
	var (
		n  = len(dst)
		n8 = n &^ (SimdBlock - 1)
	)
	CheckRows(w, stride, n)

	if n8 > 0 {
		Axpy4SSEAsm(dst[:n8], w, stride, c)
	}

	Axpy4Go(dst[n8:], w[n8:], stride, c)
}

// Ger4SSE is ger4 with SSE.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func Ger4SSE(g []float32, stride int, x []float32, c *[TileRows]float32) {
	var (
		n  = len(x)
		n8 = n &^ (SimdBlock - 1)
	)
	CheckRows(g, stride, n)

	if n8 > 0 {
		Ger4SSEAsm(g, stride, x[:n8], c)
	}

	Ger4Go(g[n8:], stride, x[n8:], c)
}

// TileAVX2 is the tile kernel with AVX2 and FMA: 4 rows, 16 columns.
//
// Benchmark: BenchmarkTile.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func TileAVX2(t *TileArgs) {
	t.CheckTile(TileRows, TileWidthWide)

	for p := range t.Panels() {
		s := t.Panel(p, TileWidthWide)
		TileAVX2Asm(&s)
	}
}

// TileSSE is the tile kernel with SSE: 4 rows, 8 columns.
//
// Benchmark: BenchmarkTile.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func TileSSE(t *TileArgs) {
	t.CheckTile(TileRows, TileWidthGo)

	for p := range t.Panels() {
		s := t.Panel(p, TileWidthGo)
		TileSSEAsm(&s)
	}
}
