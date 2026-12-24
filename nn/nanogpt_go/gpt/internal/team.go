package internal

import (
	"sync/atomic"
	"time"
)

// A Team keeps the goroutines of a Pool alive between the parallel regions (ParallelFor),
// so that a region does not start new goroutines. A training iteration has about 200
// regions, and many of them take less than 100 µs; with new goroutines each time, the
// start and the end of a region took about 50 µs.
//
// A region is a TeamJob. Run puts it in the Team, wakes the workers that sleep, and
// takes parts of the job itself until none is left. Each worker that sees the job takes
// parts too. Run returns when all items of the job are done, also when a worker did not
// see the job at all. A goroutine that waits (a worker for the next job, Run for the end
// of the job) checks for SpinTime first, and then sleeps on a channel.
//
// The sleep uses this handshake: the goroutine sets its flag (asleep, waiting), reads
// the state again, and sleeps only if nothing changed. The other side changes the state
// first, and sends a value only if it can clear the flag. Thus no wake is lost, and each
// value that is sent is received.

// SpinTime is how long a goroutine of a Team checks for work, or for the end of the
// work, before it sleeps. A wake from the channel takes tens of µs on the Jetson, and
// a goroutine that wakes late finds the parts of a short region taken: with 100 µs, the
// workers slept 70 times in each iteration of the README model, and 1 ms made 6
// threads 3% faster (2 threads 9%).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	SpinTime = time.Millisecond
)

// SpinCheck is the number of checks between two reads of the clock while a goroutine
// spins.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	SpinCheck = 64
)

// Team is the set of goroutines of a Pool after the first one (the caller of Run). The
// methods of a Team must not run at the same time, except Run in a job of Run: that call
// does the job on its own goroutine.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Team struct {
	job     atomic.Pointer[TeamJob]
	busy    atomic.Bool
	done    chan struct{}
	workers []*TeamWorker
}

// TeamWorker is one goroutine of a Team. wake gets a value when the worker sleeps and a
// job comes; quit tells the worker to end.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type TeamWorker struct {
	asleep atomic.Bool
	quit   atomic.Bool
	wake   chan struct{}
}

// TeamJob is one parallel region: fn on the items 0..n-1 in parts of chunk items, or with
// split > 0 in guided parts: the items that are left divided by split, at least chunk.
// next is the first item of the next part, done the number of items that are done.
// waiting is set when Run sleeps until the job ends.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-24 07:15: guided parts (split)
type TeamJob struct {
	fn      func(start, end int)
	n       int64
	chunk   int64
	split   int64
	next    atomic.Int64
	done    atomic.Int64
	waiting atomic.Bool
}

// NewTeam starts a Team of n goroutines (none if n < 1).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NewTeam(n int) *Team {
	t := &Team{
		job:     atomic.Pointer[TeamJob]{},
		busy:    atomic.Bool{},
		done:    make(chan struct{}, 1),
		workers: nil,
	}
	t.Resize(n)

	return t
}

// Resize stops the goroutines of the Team and starts n new ones.
//
// No benchmark: starts or stops goroutines (one time for each change of the threads).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func (t *Team) Resize(n int) {
	t.Stop()

	t.workers = make([]*TeamWorker, max(n, 0))
	seen := t.job.Load()

	for i := range t.workers {
		w := &TeamWorker{
			asleep: atomic.Bool{},
			quit:   atomic.Bool{},
			wake:   make(chan struct{}, 1),
		}
		t.workers[i] = w

		go TeamLoop(t, w, seen)
	}
}

// Stop ends the goroutines of the Team. A worker that does a part of a job ends after
// the part.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Team) Stop() {
	for _, w := range t.workers {
		w.quit.Store(true)
		WakeWorker(w)
	}

	t.workers = nil
}

// Run calls fn on parts of chunk items of 0..n-1 with the goroutines of the Team and the
// caller, and returns when all parts are done. If the Team is busy (a call of Run in a
// job), the caller does all parts itself.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *Team) Run(n, chunk int, fn func(start, end int)) {
	t.RunGuided(n, chunk, 0, fn)
}

// RunGuided is Run with guided parts for split > 0: each part is the items that are left
// divided by split, at least chunk. The first parts are large and the last ones small, so
// the goroutines end at almost the same time with few parts.
//
// Revisions:
//   - 2026-12-24 07:15: initial creation
func (t *Team) RunGuided(n, chunk, split int, fn func(start, end int)) {
	if !t.busy.CompareAndSwap(false, true) {
		fn(0, n)

		return
	}

	defer t.busy.Store(false)

	j := &TeamJob{
		fn:      fn,
		n:       int64(n),
		chunk:   int64(chunk),
		split:   int64(split),
		next:    atomic.Int64{},
		done:    atomic.Int64{},
		waiting: atomic.Bool{},
	}
	t.job.Store(j)

	for _, w := range t.workers {
		WakeWorker(w)
	}

	WorkJob(t, j)
	WaitJob(t, j)

	// the Team keeps j: without fn it does not keep the values of fn (and the model)
	j.fn = nil
}

// WakeWorker sends a value to w if it sleeps.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func WakeWorker(w *TeamWorker) {
	if w.asleep.CompareAndSwap(true, false) {
		w.wake <- struct{}{}
	}
}

// TeamLoop is the loop of a worker: it waits for a job that is not seen, and takes
// parts of it, until quit is set.
//
// Benchmark: BenchmarkTeam.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func TeamLoop(t *Team, w *TeamWorker, seen *TeamJob) {
	for {
		j := NextJob(t, w, seen)
		if w.quit.Load() {
			return
		}

		WorkJob(t, j)
		seen = j
	}
}

// NextJob waits until the job of the Team is not seen or quit is set, and gives the job.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NextJob(t *Team, w *TeamWorker, seen *TeamJob) *TeamJob {
	var j *TeamJob

	ready := func() bool {
		j = t.job.Load()

		return j != seen || w.quit.Load()
	}

	if Spin(ready) {
		return j
	}

	w.asleep.Store(true)

	if ready() && w.asleep.CompareAndSwap(true, false) {
		return j
	}

	<-w.wake

	return t.job.Load()
}

// WorkJob takes parts of j until none is left. The goroutine that does the last part
// wakes Run if it sleeps.
//
// Benchmark: BenchmarkTeam.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-24 07:15: guided parts (split)
func WorkJob(t *Team, j *TeamJob) {
	for {
		s, e := TakePart(j)
		if s >= j.n {
			return
		}

		j.fn(int(s), int(e))

		if j.done.Add(e-s) == j.n && j.waiting.CompareAndSwap(true, false) {
			t.done <- struct{}{}
		}
	}
}

// TakePart takes the next part s..e-1 of j; s >= j.n if no part is left.
//
// Benchmark: BenchmarkTeam.
//
// Revisions:
//   - 2026-12-24 07:15: initial creation
func TakePart(j *TeamJob) (int64, int64) {
	if j.split == 0 {
		s := j.next.Add(j.chunk) - j.chunk

		return s, min(s+j.chunk, j.n)
	}

	for {
		s := j.next.Load()
		if s >= j.n {
			return s, s
		}

		e := min(s+max(j.chunk, (j.n-s)/j.split), j.n)
		if j.next.CompareAndSwap(s, e) {
			return s, e
		}
	}
}

// WaitJob waits until all items of j are done.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func WaitJob(t *Team, j *TeamJob) {
	ready := func() bool {
		return j.done.Load() == j.n
	}

	if Spin(ready) {
		return
	}

	j.waiting.Store(true)

	if ready() && j.waiting.CompareAndSwap(true, false) {
		return
	}

	<-t.done
}

// Spin calls ready until it gives true (Spin gives true) or SpinTime has passed (Spin
// gives false).
//
// Benchmark: BenchmarkTeam.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func Spin(ready func() bool) bool {
	start := time.Now()

	for i := 1; ; i++ {
		if ready() {
			return true
		}

		if i%SpinCheck == 0 && time.Since(start) > SpinTime {
			return false
		}
	}
}
