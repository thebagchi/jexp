package internal

// The work of the unigram trainer on several goroutines. The items (words or pieces) are in
// blocks of BlockItems. The sum of float64 values depends on their order. Thus the goroutines
// only find the shares of the words, and InOrder adds them in the order of the blocks: the
// vocabulary is the same for each number of goroutines.

import (
	"runtime"
	"sync"
	"sync/atomic"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/safe"
)

// BlockItems is the number of items in a block.
//
// Revisions:
//   - 2026-12-21 22:50: initial creation
const (
	BlockItems = 64
)

// ThreadCount gives the number of goroutines for the setting n: one for each CPU if n is less
// than 1.
//
// Revisions:
//   - 2026-12-21 22:50: initial creation
func ThreadCount(n int) int {
	if n < 1 {
		return runtime.NumCPU()
	}

	return n
}

// RunBlocks calls work for all blocks of n items, with at most threads goroutines. Calls with
// the same worker, a number from 0, do not run at the same time. After a panic of work no
// goroutine takes a new block, and RunBlocks panics with the first panic (a *safe.PanicError)
// when all goroutines end.
//
// Benchmark: BenchmarkTrainThreads.
//
// Revisions:
//   - 2026-12-21 22:50: initial creation
//   - 2026-12-28 11:00: a panic of work goes to the caller
func RunBlocks(threads, n int, work func(worker, start, end int)) {
	var (
		next atomic.Int64
		wg   sync.WaitGroup
		slot safe.Slot
	)

	run := func(worker int) {
		defer func() {
			if v := recover(); v != nil {
				slot.Keep(v)
				next.Store(int64(n)) // no new blocks
			}
		}()

		for {
			start := int(next.Add(BlockItems)) - BlockItems
			if start >= n {
				return
			}

			work(worker, start, min(start+BlockItems, n))
		}
	}

	for worker := 1; worker < min(threads, (n+BlockItems-1)/BlockItems); worker++ {
		wg.Go(func() {
			run(worker)
		})
	}

	run(0)
	wg.Wait()
	slot.Raise()
}

// Share is the use of a piece by the splits of a word: part is the probability that a split
// uses it. word is the position in the list of words.
//
// Revisions:
//   - 2026-12-21 22:50: initial creation
type Share struct {
	id, word int32
	part     float64
}

// InOrder gives the shares of the blocks to add, one block at a time, from the first block to
// the last one. A goroutine never waits for a block of a different goroutine: the shares of a
// block that comes too early stay in early.
//
// Revisions:
//   - 2026-12-21 22:50: initial creation
type InOrder struct {
	add   func(shares []Share)
	mutex sync.Mutex
	early map[int][]Share
	free  [][]Share
	next  int
	busy  bool
}

// NewInOrder gives an InOrder that starts at block 0.
//
// Revisions:
//   - 2026-12-21 22:50: initial creation
func NewInOrder(add func(shares []Share)) *InOrder {
	return &InOrder{
		add:   add,
		mutex: sync.Mutex{},
		early: map[int][]Share{},
		free:  nil,
		next:  0,
		busy:  false,
	}
}

// Buffer gives an empty list for the shares of a block.
//
// Revisions:
//   - 2026-12-21 22:50: initial creation
func (o *InOrder) Buffer() []Share {
	o.mutex.Lock()
	defer o.mutex.Unlock()

	last := len(o.free) - 1
	if last < 0 {
		return nil
	}

	buf := o.free[last]
	o.free = o.free[:last]

	return buf[:0]
}

// Put takes the shares of a block. It adds them, and the blocks after it that are there, if it
// is the turn of the block and no other goroutine adds shares now.
//
// Benchmark: BenchmarkTrainThreads.
//
// Revisions:
//   - 2026-12-21 22:50: initial creation
func (o *InOrder) Put(block int, shares []Share) {
	ready, ok := o.Start(block, shares)

	for ok {
		o.add(ready)
		ready, ok = o.Next(ready)
	}
}

// Start keeps the shares of a block. It gives the shares to add, if the caller must add some.
//
// Revisions:
//   - 2026-12-21 22:50: initial creation
func (o *InOrder) Start(block int, shares []Share) ([]Share, bool) {
	o.mutex.Lock()
	defer o.mutex.Unlock()

	o.early[block] = shares

	if o.busy {
		return nil, false
	}

	return o.Take()
}

// Next takes back the shares that the caller added. It gives the shares of the next block.
//
// Revisions:
//   - 2026-12-21 22:50: initial creation
func (o *InOrder) Next(added []Share) ([]Share, bool) {
	o.mutex.Lock()
	defer o.mutex.Unlock()

	o.free = append(o.free, added)

	return o.Take()
}

// Take gives the shares of the next block, if they are there. The mutex must be locked.
//
// Revisions:
//   - 2026-12-21 22:50: initial creation
func (o *InOrder) Take() ([]Share, bool) {
	ready, ok := o.early[o.next]
	if ok {
		delete(o.early, o.next)
		o.next++
	}

	o.busy = ok

	return ready, ok
}
