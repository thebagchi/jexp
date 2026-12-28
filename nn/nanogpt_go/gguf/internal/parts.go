package internal

// Parts: the values of a tensor are converted in parts of PartValues values, by several
// goroutines. A goroutine reads a part from the file and converts it, or converts a part for
// the writer; thus the raw bytes of a full tensor are never in the memory.

import (
	"runtime"
	"sync"
	"sync/atomic"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/safe"
)

// PartValues is the number of values in a part: a multiple of the block length of all types.
// The float32 values of a part (256 KiB) fit in the L2 cache.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
const (
	PartValues = 1 << 16
)

// ThreadCount gives the number of goroutines for the setting n: one for each CPU if n is less
// than 1.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
func ThreadCount(n int) int {
	if n < 1 {
		return runtime.NumCPU()
	}

	return n
}

// PartFunc converts the values start..end-1 of a tensor. worker is the number of the goroutine,
// from 0: calls with the same worker do not run at the same time, thus they can share a buffer.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
type PartFunc func(worker, start, end int) error

// RunParts calls fn for all parts of n values, with at most threads goroutines. It gives an
// error if a call of fn does; then some parts can be left out. After a panic of fn no
// goroutine takes a new part, and RunParts panics with the first panic (a *safe.PanicError)
// when all goroutines end.
//
// Benchmark: BenchmarkThreads.
//
// Revisions:
//   - 2026-12-21 21:09: initial creation
//   - 2026-12-28 11:00: a panic of fn goes to the caller
func RunParts(threads, n int, fn PartFunc) error {
	var (
		workers = min(threads, (n+PartValues-1)/PartValues)
		next    atomic.Int64
		wg      sync.WaitGroup
		once    sync.Once
		failed  error
		slot    safe.Slot
	)

	work := func(worker int) {
		defer func() {
			if v := recover(); v != nil {
				slot.Keep(v)
				next.Store(int64(n)) // no new parts
			}
		}()

		for {
			start := int(next.Add(PartValues)) - PartValues
			if start >= n {
				return
			}

			if err := fn(worker, start, min(start+PartValues, n)); err != nil {
				next.Store(int64(n)) // no new parts

				once.Do(func() {
					failed = err
				})
			}
		}
	}

	for worker := 1; worker < workers; worker++ {
		wg.Go(func() {
			work(worker)
		})
	}

	work(0)
	wg.Wait()
	slot.Raise()

	return failed
}
