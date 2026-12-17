package internal

import (
	"fmt"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
)

// Exec are the run-time settings of the model: the number of goroutines and the kernel
// set. Zero values select the defaults: one goroutine for each CPU and the best kernels.
// The kernel sets are in simd/algo.
type Exec struct {
	threads int
	kernels string
}

// KernelNames gives the names of the kernel sets of this CPU and build, best first.
func KernelNames() []string {
	return algo.KernelNames()
}

// Apply sets the number of goroutines and the kernel set.
func (m *GPT) Apply(e Exec) error {
	m.SetThreads(e.threads)

	k, err := algo.FindKernels(e.kernels)
	if err != nil {
		return fmt.Errorf("apply: %w", err)
	}

	m.workers.kern = k

	return nil
}

// Kernels gives the name of the kernel set of the model.
func (m *GPT) Kernels() string {
	return m.workers.kern.Name()
}
