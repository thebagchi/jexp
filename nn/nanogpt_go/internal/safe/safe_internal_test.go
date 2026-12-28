package safe

import (
	"bytes"
	"errors"
	"strings"
	"sync"
	"testing"
)

// ErrBoom is the panic value of TestSlot.
//
// Revisions:
//   - 2026-12-28 11:00: initial creation
var (
	ErrBoom = errors.New("boom")
)

// SlotGoroutines is the number of goroutines of TestSlot.
//
// Revisions:
//   - 2026-12-28 11:00: initial creation
const (
	SlotGoroutines = 8
)

// TestSlot checks that Raise panics with the first panic of the goroutines, with the
// value and the stack, and that the slot is then empty.
//
// Revisions:
//   - 2026-12-28 11:00: initial creation
func TestSlot(t *testing.T) {
	t.Parallel()

	var (
		slot Slot
		wg   sync.WaitGroup
	)

	for i := range SlotGoroutines {
		wg.Go(func() {
			defer slot.Catch()

			if i%2 == 1 {
				panic(ErrBoom)
			}
		})
	}

	wg.Wait()

	p := Raised(t, &slot)
	if v, _ := p.Value().(error); !errors.Is(v, ErrBoom) || !errors.Is(p, ErrBoom) ||
		!strings.Contains(p.Error(), "boom") ||
		!strings.Contains(p.Error(), "goroutine") {
		t.Errorf("panic %q", p.Error())
	}

	if v := Recovered(slot.Raise); v != nil {
		t.Errorf("second Raise: %v", v)
	}
}

// TestMainExit checks the exit code of Main and its text after a panic and after a
// *PanicError.
//
// Revisions:
//   - 2026-12-28 11:00: initial creation
func TestMainExit(t *testing.T) {
	t.Parallel()

	var out bytes.Buffer

	code := Main(&out, func() int {
		return 3
	})
	if code != 3 || out.Len() != 0 {
		t.Errorf("code %d, text %q", code, out.String())
	}

	code = Main(&out, func() int {
		panic("boom")
	})
	if code != ExitPanic || !strings.HasPrefix(out.String(), "panic: boom\n") {
		t.Errorf("code %d, text %q", code, out.String())
	}

	out.Reset()

	var slot Slot

	slot.Keep("worker")

	if code := Main(&out, func() int {
		slot.Raise()

		return 0
	}); code != ExitPanic || !strings.HasPrefix(out.String(), "panic: worker\n") ||
		!strings.Contains(out.String(), "the goroutine that waited") {
		t.Errorf("code %d, text %q", code, out.String())
	}
}

// Raised calls Raise and gives its panic; it stops the test without one.
//
// Revisions:
//   - 2026-12-28 11:00: initial creation
func Raised(t *testing.T, slot *Slot) *PanicError {
	t.Helper()

	p, ok := Recovered(slot.Raise).(*PanicError)
	if !ok {
		t.Fatal("no *PanicError")
	}

	return p
}

// Recovered calls fn and gives the value of its panic, or nil (must.Recovered imports this
// package).
//
// Revisions:
//   - 2026-12-28 11:00: initial creation
func Recovered(fn func()) any {
	var v any

	func() {
		defer func() {
			v = recover()
		}()

		fn()
	}()

	return v
}
