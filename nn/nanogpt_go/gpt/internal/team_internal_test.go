package internal

import (
	"sync/atomic"
	"testing"
	"time"
)

// TeamPause is longer than SpinTime, so that the goroutines of a Team sleep.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	TeamPause = 3 * SpinTime
)

// TeamCase is one call of Run in TestTeam: n items in parts of chunk, and each part
// takes pause.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type TeamCase struct {
	n, chunk int
	pause    time.Duration
}

// TestTeam checks that Run does each item once: with fast and slow parts, after the
// workers sleep, in a job of Run, after Resize and after Stop.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func TestTeam(t *testing.T) {
	t.Parallel()

	team := NewTeam(3)
	t.Cleanup(team.Stop)

	for _, n := range []int{1, 2, 7, 64, 1000} {
		for _, chunk := range []int{1, 3, 100} {
			RunCounts(t, team, TeamCase{n: n, chunk: chunk, pause: 0})
		}
	}

	time.Sleep(TeamPause)
	RunCounts(t, team, TeamCase{n: 8, chunk: 1, pause: TeamPause})

	var inner atomic.Int64

	team.Run(4, 1, func(s, e int) {
		team.Run(5, 1, func(s, e int) {
			inner.Add(int64(e - s))
		})
	})

	if inner.Load() != 4*5 {
		t.Errorf("Run in a job: %d items, want %d", inner.Load(), 4*5)
	}

	team.Resize(5)
	RunCounts(t, team, TeamCase{n: 100, chunk: 2, pause: 0})
	team.Stop()
	RunCounts(t, team, TeamCase{n: 100, chunk: 2, pause: 0})
}

// RunCounts runs the case c with team and checks that each item was done once.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func RunCounts(t *testing.T, team *Team, c TeamCase) {
	t.Helper()

	counts := make([]atomic.Int32, c.n)

	team.Run(c.n, c.chunk, func(s, e int) {
		time.Sleep(c.pause)

		for i := s; i < e; i++ {
			counts[i].Add(1)
		}
	})

	for i := range counts {
		if n := counts[i].Load(); n != 1 {
			t.Fatalf("n %d, chunk %d: item %d done %d times", c.n, c.chunk, i, n)
		}
	}
}
