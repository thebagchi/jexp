package progress

import (
	"errors"
	"sync"
	"testing"
)

// TestProgress checks the values of a Progress: Fraction in [0, 1], -1 without a total, and
// String with and without a total.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
func TestProgress(t *testing.T) {
	t.Parallel()

	for _, c := range []struct {
		p    Progress
		frac float64
		text string
	}{
		{New(StepEncode, UnitBytes, 1, 4), 0.25, "encode: 1 of 4 bytes"},
		{New(StepTrain, UnitIterations, 5, 4), 1, "train: 5 of 4 iterations"},
		{New(StepDownload, UnitBytes, -1, 4), 0, "download: -1 of 4 bytes"},
		{New(StepDownload, UnitBytes, 7, 0), -1, "download: 7 bytes"},
	} {
		if got := c.p.Fraction(); got != c.frac {
			t.Errorf("%v: Fraction %v, want %v", c.p, got, c.frac)
		}

		if got := c.p.String(); got != c.text {
			t.Errorf("String %q, want %q", got, c.text)
		}
	}

	p := New(StepCheck, UnitFiles, 2, 3)
	if p.Step() != StepCheck || p.Unit() != UnitFiles || p.Done() != 2 || p.Total() != 3 {
		t.Errorf("fields of %v", p)
	}
}

// TestReporter checks a Reporter: a nil one sends nothing, and the calls from several
// goroutines come one at a time.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
func TestReporter(t *testing.T) {
	t.Parallel()

	if r := NewReporter(nil); r != nil || r.Send(New(StepBench, UnitSteps, 1, 1)) != nil {
		t.Error("the Reporter of a nil Func sends")
	}

	var (
		calls, inside int
		wg            sync.WaitGroup
		r             = NewReporter(func(Progress) {
			inside++
			if inside != 1 {
				t.Error("two calls at the same time")
			}

			calls++
			inside--
		})
	)

	for i := range 8 {
		wg.Go(func() {
			for range 100 {
				v := New(StepPrepare, UnitFiles, int64(i), 1)
				if err := r.Send(v); err != nil {
					t.Error(err)
				}
			}
		})
	}

	wg.Wait()

	if calls != 800 {
		t.Errorf("%d calls, want 800", calls)
	}
}

// TestReporterPanic checks that after a panic of the Func each Send gives ErrPanic and calls
// the Func no more.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
func TestReporterPanic(t *testing.T) {
	t.Parallel()

	var (
		calls = 0
		r     = NewReporter(func(Progress) {
			calls++

			panic("a bad progress function")
		})
	)

	for range 2 {
		if err := r.Send(New(StepSample, UnitSamples, 1, 2)); !errors.Is(err, ErrPanic) {
			t.Errorf("Send: %v, want ErrPanic", err)
		}
	}

	if calls != 1 {
		t.Errorf("%d calls after a panic, want 1", calls)
	}
}
