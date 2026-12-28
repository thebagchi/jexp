package internal

// Parallel regions without a new closure in each call. A closure that ParallelFor gets
// goes to the heap (the goroutines of the Team see it), with the values that it captures:
// one to three heap objects of about 200 bytes for each region. One new token of GPT-2
// has about 60 regions, and Generate made about 40 KB of garbage for each token. A Task
// keeps the arguments of a region and a func value that is made one time.

import (
	"sync"
)

// Parts is the constraint of the arguments A of a Task: *A has the method Part, which does
// the items s..e-1 of the region.
//
// Revisions:
//   - 2026-12-28 00:30: initial creation
type Parts[A any] interface {
	*A
	Part(s, e int)
}

// Task is a parallel region of kind A: the arguments (args) and the func value fn, which
// calls Part of args. Set args, call ParallelFor or ParallelForGuided with fn, and give
// the Task back to its TaskPool.
//
// Revisions:
//   - 2026-12-28 00:30: initial creation
type Task[A any, P Parts[A]] struct {
	args A
	fn   func(s, e int)
}

// TaskPool keeps the Tasks of one kind between the calls. One call uses a Task at a
// time; a call in a region of the same kind gets another Task.
//
// Revisions:
//   - 2026-12-28 00:30: initial creation
type TaskPool[A any, P Parts[A]] struct {
	pool sync.Pool
}

// Get gives a Task of an earlier call, or a new one with its func value.
//
// Revisions:
//   - 2026-12-28 00:30: initial creation
func (tp *TaskPool[A, P]) Get() *Task[A, P] {
	if t, ok := tp.pool.Get().(*Task[A, P]); ok {
		return t
	}

	t := new(Task[A, P])
	t.fn = func(s, e int) {
		P(&t.args).Part(s, e)
	}

	return t
}

// Put clears the arguments of t, so that the pool keeps no buffers of the model, and keeps
// t for the next call.
//
// Revisions:
//   - 2026-12-28 00:30: initial creation
func (tp *TaskPool[A, P]) Put(t *Task[A, P]) {
	var zero A

	t.args = zero
	tp.pool.Put(t)
}

// Tasks are the TaskPools of the regions of a forward pass with one new token: the
// columns of a product of few rows (ForwardAdd) and of a product with the GELU
// (ForwardGelu), the heads of the cached attention, the rows of the layernorm and of
// the embeddings; and the arguments of the NormForward kernel (norm, algo.NormArgs).
//
// Revisions:
//   - 2026-12-28 00:30: initial creation
type Tasks struct {
	columns TaskPool[ColumnsArgs, *ColumnsArgs]
	gelu    TaskPool[GeluArgs, *GeluArgs]
	heads   TaskPool[HeadsArgs, *HeadsArgs]
	norm    TaskPool[NormRowsArgs, *NormRowsArgs]
	encoder TaskPool[EncoderArgs, *EncoderArgs]
	normArg sync.Pool
}
