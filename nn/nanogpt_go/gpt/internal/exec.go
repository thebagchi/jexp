package internal

import (
	"fmt"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
)

// Exec are the run-time settings of the model: the number of goroutines, the kernel set and
// the integer dot products (WithIntDot), and the Q8 KV cache (WithCacheQ8). Zero values
// select the defaults: one goroutine for each CPU, the best kernels, float32 activations,
// and the KV cache of the kernel set (float16 or float32).
// The kernel sets are in simd/algo.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-22 13:32: 8-bit activations with integer dot products (--int8)
//   - 2026-12-27 06:00: the Q8 KV cache
type Exec struct {
	threads int
	kernels string
	intDot  bool
	cacheQ8 bool
}

// KernelNames gives the names of the kernel sets of this CPU and build, best first.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func KernelNames() []string {
	return algo.KernelNames()
}

// Apply sets the number of goroutines, the kernel set, the integer dot products and the
// kind of the KV cache (for the next ResetCache).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-22 13:32: 8-bit activations with integer dot products (--int8)
//   - 2026-12-23 22:08: packed Q4 rows for the integer dot products
//   - 2026-12-27 06:00: the Q8 KV cache
//   - 2026-12-28 10:00: ErrState for a closed model (CheckModel)
//   - 2026-12-28 16:00: the error of PackQuant
func (m *GPT) Apply(e Exec) error {
	if err := CheckModel(m); err != nil {
		return err
	}

	m.SetThreads(e.threads)

	k, err := algo.FindKernels(e.kernels)
	if err != nil {
		return fmt.Errorf("apply: %w", err)
	}

	m.workers.kern = k
	m.workers.intDot = e.intDot
	m.kv.q8 = e.cacheQ8

	return PackQuant(m)
}

// PackQuant makes the packed copy of each Q4 and Q8 tensor (QMatrix.PackInt) for the
// integer dot products, or frees it without them: ~the memory of these tensors once more
// (GPT-2: +123 MB for q8_0, +42 MB for q4_0 and q1_0 with the Q8 token table), but a token
// reads only the packed copy (the blocked product of a prompt the other).
//
// No benchmark: a loop over the tensors; BenchmarkPackInt (simd/algo) measures PackInt.
//
// Revisions:
//   - 2026-12-23 22:08: initial creation
//   - 2026-12-24 07:15: packed Q8 rows for the integer dot products
//   - 2026-12-28 00:30: clear the matrices of the layers (QuantRows)
//   - 2026-12-28 08:00: a function, not a method (not public API)
//   - 2026-12-28 16:00: the matrices of the layers again (LayerRows)
func PackQuant(m *GPT) error {
	for _, t := range m.quant {
		switch {
		case t == nil:
		case m.workers.intDot:
			t.PackInt()
		default:
			t.UnpackInt()
		}
	}

	return LayerRows(m)
}

// Kernels gives the name of the kernel set of the model; "" for a closed model (or the zero
// GPT).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 10:00: "" for a closed model
func (m *GPT) Kernels() string {
	if m.workers.kern == nil {
		return ""
	}

	return m.workers.kern.Name()
}
