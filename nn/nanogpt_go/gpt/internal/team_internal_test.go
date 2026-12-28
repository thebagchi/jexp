package internal

import (
	"sync/atomic"
	"testing"
	"time"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
)

// TeamPause is longer than SpinTime, so that the goroutines of a Team sleep.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	TeamPause = 3 * SpinTime
)

// TeamCase is one call of Run in TestTeam: n items in parts of chunk (guided parts with
// split > 0, Team.RunGuided), and each part takes pause.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-24 07:15: guided parts (split)
type TeamCase struct {
	n, chunk, split int
	pause           time.Duration
}

// TestTeam checks that Run does each item once: with fixed and guided parts, fast and
// slow parts, after the workers sleep, in a job of Run, after Resize and after Stop.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-24 07:15: guided parts (split)
func TestTeam(t *testing.T) {
	t.Parallel()

	team := NewTeam(3)
	t.Cleanup(team.Stop)

	for _, n := range []int{1, 2, 7, 64, 1000} {
		for _, chunk := range []int{1, 3, 100} {
			RunCounts(t, team, TeamCase{n: n, chunk: chunk, split: 0, pause: 0})
			RunCounts(t, team, TeamCase{n: n, chunk: chunk, split: 4, pause: 0})
		}
	}

	time.Sleep(TeamPause)
	RunCounts(t, team, TeamCase{n: 8, chunk: 1, split: 0, pause: TeamPause})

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
	RunCounts(t, team, TeamCase{n: 100, chunk: 2, split: 0, pause: 0})
	team.Stop()
	RunCounts(t, team, TeamCase{n: 100, chunk: 2, split: 0, pause: 0})
}

// RunCounts runs the case c with team and checks that each item was done once.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-24 07:15: guided parts (split)
func RunCounts(t *testing.T, team *Team, c TeamCase) {
	t.Helper()

	counts := make([]atomic.Int32, c.n)

	team.RunGuided(c.n, c.chunk, c.split, func(s, e int) {
		time.Sleep(c.pause)

		for i := s; i < e; i++ {
			counts[i].Add(1)
		}
	})

	for i := range counts {
		if n := counts[i].Load(); n != 1 {
			t.Fatalf("n %d, chunk %d, split %d: item %d done %d times",
				c.n, c.chunk, c.split, i, n)
		}
	}
}

// TeamRegions is the number of short regions of TestTeamRing.
//
// Revisions:
//   - 2026-12-28 00:30: initial creation
const (
	TeamRegions = 50000
)

// TestTeamRing runs TeamRegions short regions one after the other, so that late workers
// meet the TeamJob structs of the ring again, and checks that each region does each item
// once.
//
// Revisions:
//   - 2026-12-28 00:30: initial creation
func TestTeamRing(t *testing.T) {
	t.Parallel()

	team := NewTeam(3)
	t.Cleanup(team.Stop)

	var counts [TeamRegions][4]atomic.Int32

	for r := range TeamRegions {
		team.RunGuided(len(counts[r]), 1, r%2*2, func(s, e int) {
			for i := s; i < e; i++ {
				counts[r][i].Add(1)
			}
		})
	}

	for r := range counts {
		for i := range counts[r] {
			if n := counts[r][i].Load(); n != 1 {
				t.Fatalf("region %d: item %d done %d times", r, i, n)
			}
		}
	}
}

// TestTeamAllocs checks that a region with a func value that exists makes no heap object
// (the TeamJob structs of the ring).
//
// Revisions:
//   - 2026-12-28 00:30: initial creation
//
//nolint:paralleltest // AllocsPerRun counts the objects of all goroutines
func TestTeamAllocs(t *testing.T) {
	var (
		team = NewTeam(3)
		sums [64]atomic.Int64
		fn   = func(s, e int) {
			for i := s; i < e; i++ {
				sums[i].Add(1)
			}
		}
	)

	t.Cleanup(team.Stop)

	n := testing.AllocsPerRun(1000, func() {
		team.Run(len(sums), 4, fn)
	})
	if n != 0 {
		t.Errorf("Run: %.1f heap objects for each region, want 0", n)
	}
}

// TeamPanicItems is the number of items of the jobs of TestTeamPanic.
//
// Revisions:
//   - 2026-12-28 11:00: initial creation
const (
	TeamPanicItems = 1000
)

// TestTeamPanic checks that a panic of a part goes to the caller of Run as a *safe.PanicError,
// with fixed and guided parts, for the first, a middle and the last part (part 0 sleeps,
// so the workers take the other parts), and when each part panics; the Team then does the
// next job.
//
// Revisions:
//   - 2026-12-28 11:00: initial creation
func TestTeamPanic(t *testing.T) {
	t.Parallel()

	team := NewTeam(3)
	t.Cleanup(team.Stop)

	for _, split := range []int{0, 4} {
		for _, bad := range []int{0, TeamPanicItems / 2, TeamPanicItems - 1} {
			p := must.Panic(t, func() {
				team.RunGuided(TeamPanicItems, 10, split, func(s, e int) {
					if s == 0 {
						time.Sleep(TeamPause)
					}

					if s <= bad && bad < e {
						panic(bad)
					}
				})
			})
			if p.Value() != bad {
				t.Errorf("split %d: panic %v, want %d", split, p.Value(), bad)
			}

			RunCounts(
				t,
				team,
				TeamCase{n: TeamPanicItems, chunk: 10, split: split, pause: 0},
			)
		}
	}

	_ = must.Panic(t, func() {
		team.Run(TeamPanicItems, 1, func(int, int) {
			panic("each part")
		})
	})
	RunCounts(t, team, TeamCase{n: TeamPanicItems, chunk: 1, split: 0, pause: 0})
}
