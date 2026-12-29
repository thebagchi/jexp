package internal

import (
	"runtime"
	"sync/atomic"
	"time"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/safe"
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
//
// The jobs are TeamJobRing structs that Run uses again in turn, so a region makes no heap
// object. gen counts the jobs; job g is jobs[g % TeamJobRing]. A worker that sees job g
// adds itself to its users, then reads gen again: if gen is not g, the worker leaves the
// job without a look at its fields. Run writes the fields of a job only when it has no
// users, and before it sets job and gen. Thus a worker that is late (it still has job g
// when Run needs the struct for job g + TeamJobRing) either is a user, and Run waits for
// it, or sees another gen and does not read the fields.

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

// CacheLine is the size of a cache line (64 bytes on the A78AE and on x86-64). The fields
// of a TeamJob that the workers write (next, done) are in their own line: in the line of
// the fields that they only read (fn, n, chunk, split), each write made the other cores
// read the line again (false sharing). Kit, 6 threads: BenchmarkTeam 9.0 -> 4.8 µs,
// BenchmarkTeamGuided 11.3 -> 9.3 µs, BenchmarkGenerate/owt 4.27 -> 3.99 ms. users has a
// line of its own too: each worker adds to it when it joins a job, while the others take
// parts from next. Kit: BenchmarkTeam 4.76 -> 4.52 µs, BenchmarkTeamGuided 9.37 -> 8.37 µs.
//
// Revisions:
//   - 2026-12-29 09:00: initial creation
//   - 2026-12-29 20:00: users in its own line
const (
	CacheLine = 64
)

// TeamJobRing is the number of TeamJob structs that Run uses in turn. With more than one,
// Run almost never waits for a late worker.
//
// Revisions:
//   - 2026-12-28 00:30: initial creation
const (
	TeamJobRing = 4
)

// Team is the set of goroutines of a Pool after the first one (the caller of Run). The
// methods of a Team must not run at the same time, except Run in a job of Run: that call
// does the job on its own goroutine. job is the last job, gen its number, jobs the ring
// of the TeamJob structs. fault keeps the first panic of the fn of the job: one job runs
// at a time, and a worker keeps its panic before the job ends.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 00:30: a ring of jobs and the number of the job (gen)
//   - 2026-12-29 09:00: fault (from TeamJob: a TeamJob of 64 bytes was slower)
type Team struct {
	job     atomic.Pointer[TeamJob]
	gen     atomic.Uint64
	busy    atomic.Bool
	done    chan struct{}
	workers []*TeamWorker
	jobs    [TeamJobRing]TeamJob
	fault   safe.Slot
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
// waiting is set when Run sleeps until the job ends. users is the number of workers that
// look at the job. The fields that the workers write are in their own cache line
// (CacheLine), and users in one more line.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-24 07:15: guided parts (split)
//   - 2026-12-28 00:30: the users of a job of the ring
//   - 2026-12-28 11:00: the first panic of fn (fault)
//   - 2026-12-29 09:00: fault in Team; next, done, waiting and users in their own cache line
//   - 2026-12-29 20:00: users in its own cache line (not with next and done)
type TeamJob struct {
	fn      func(start, end int)
	n       int64
	chunk   int64
	split   int64
	_       [CacheLine]byte
	next    atomic.Int64
	done    atomic.Int64
	waiting atomic.Bool
	_       [CacheLine]byte
	users   atomic.Int32
	_       [CacheLine]byte
}

// NewTeam starts a Team of n goroutines (none if n < 1).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NewTeam(n int) *Team {
	t := &Team{
		job:     atomic.Pointer[TeamJob]{},
		gen:     atomic.Uint64{},
		busy:    atomic.Bool{},
		done:    make(chan struct{}, 1),
		workers: nil,
		jobs:    [TeamJobRing]TeamJob{},
		fault:   safe.Slot{},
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
	seen := t.gen.Load()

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
// the goroutines end at almost the same time with few parts. If fn panics on a goroutine
// of the Team or on the caller, RunGuided panics on the caller with the first panic (a
// *safe.PanicError) after the job ends; the Team can do the next job.
//
// Revisions:
//   - 2026-12-24 07:15: initial creation
//   - 2026-12-28 00:30: the jobs of the ring (no heap object for each region)
//   - 2026-12-28 11:00: a panic of fn goes to the caller
//   - 2026-12-29 09:00: the panic from t.fault
func (t *Team) RunGuided(n, chunk, split int, fn func(start, end int)) {
	if !t.busy.CompareAndSwap(false, true) {
		fn(0, n)

		return
	}

	defer t.busy.Store(false)

	var (
		g = t.gen.Load() + 1
		j = &t.jobs[g%TeamJobRing]
	)

	// a late worker of job g - TeamJobRing only takes no part and leaves
	for j.users.Load() != 0 {
		runtime.Gosched()
	}

	j.fn, j.n, j.chunk, j.split = fn, int64(n), int64(chunk), int64(split)
	j.next.Store(0)
	j.done.Store(0)
	j.waiting.Store(false)
	t.job.Store(j)
	t.gen.Store(g)

	for _, w := range t.workers {
		WakeWorker(w)
	}

	WorkJob(t, j)
	WaitJob(t, j)

	// the Team keeps j: without fn it does not keep the values of fn (and the model)
	j.fn = nil

	t.fault.Raise()
}

// JoinJob adds the worker to the users of j, the job of number g, if g is still the last
// job; else it gives false, and the worker does not look at j. Give a true back with
// j.users.Add(-1).
//
// Revisions:
//   - 2026-12-28 00:30: initial creation
func JoinJob(t *Team, j *TeamJob, g uint64) bool {
	j.users.Add(1)

	if t.gen.Load() == g {
		return true
	}

	j.users.Add(-1)

	return false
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
//   - 2026-12-28 00:30: the number of the job (gen) and its users
func TeamLoop(t *Team, w *TeamWorker, seen uint64) {
	for {
		j, g := NextJob(t, w, seen)
		if w.quit.Load() {
			return
		}

		if JoinJob(t, j, g) {
			WorkJob(t, j)
			j.users.Add(-1)
		}

		seen = g
	}
}

// NextJob waits until the number of the last job (gen) is not seen or quit is set, and
// gives the job and its number. It reads gen before job, so the job is job g or a later
// one (Run sets job before gen); JoinJob then checks g.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 00:30: the number of the job (gen)
func NextJob(t *Team, w *TeamWorker, seen uint64) (*TeamJob, uint64) {
	var g uint64

	ready := func() bool {
		g = t.gen.Load()

		return g != seen || w.quit.Load()
	}

	if Spin(ready) {
		return t.job.Load(), g
	}

	w.asleep.Store(true)

	if ready() && w.asleep.CompareAndSwap(true, false) {
		return t.job.Load(), g
	}

	<-w.wake

	g = t.gen.Load()

	return t.job.Load(), g
}

// WorkJob takes parts of j until none is left. The goroutine that does the last part
// wakes Run if it sleeps. A panic of fn ends the job (StopJob); t.fault keeps it.
//
// Benchmark: BenchmarkTeam.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
//   - 2026-12-24 07:15: guided parts (split)
//   - 2026-12-28 11:00: a panic of fn ends the job
//   - 2026-12-29 09:00: the panic in t.fault
func WorkJob(t *Team, j *TeamJob) {
	var s, e int64

	defer func() {
		if v := recover(); v != nil {
			t.fault.Keep(v)
			StopJob(t, j, e-s)
		}
	}()

	for {
		s, e = TakePart(j)
		if s >= j.n {
			return
		}

		j.fn(int(s), int(e))
		EndPart(t, j, e-s)
	}
}

// EndPart counts n items of j as done. The goroutine that ends the job wakes Run if it
// sleeps.
//
// Revisions:
//   - 2026-12-28 11:00: initial creation (from WorkJob)
func EndPart(t *Team, j *TeamJob, n int64) {
	if j.done.Add(n) == j.n && j.waiting.CompareAndSwap(true, false) {
		t.done <- struct{}{}
	}
}

// StopJob ends j after a panic in a part of n items: no goroutine takes a new part, and the
// items of the part and of the parts that nobody took count as done.
//
// Revisions:
//   - 2026-12-28 11:00: initial creation
func StopJob(t *Team, j *TeamJob, n int64) {
	left := max(0, j.n-j.next.Swap(j.n))
	EndPart(t, j, n+left)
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
