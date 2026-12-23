package internal

import (
	"bytes"
	"context"
	"encoding/csv"
	"errors"
	"fmt"
	"io"
	"math"
	"os/exec"
	"strconv"
	"strings"
)

// The units that benchcheck checks: the time and the heap objects of each loop. A smaller
// value is better for both. B/s and the metrics of the benchmarks (tokens/s) follow from
// the time; B/op follows from the heap objects.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
const (
	UnitTime   = "sec/op"
	UnitAllocs = "allocs/op"
)

// The columns of a row of benchstat -format csv: the name, the median and the confidence
// interval of the baseline, the same of the new run, the change ("~" when it is not real)
// and the p-value ("p=0.000 n=10").
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
const (
	ColName = iota
	ColOld
	ColOldCI
	ColNew
	ColNewCI
	ColDelta
	ColP
)

// ChangeFormat is the line of a change in the report: the kind, the change in percent, the
// p-value, the benchmark, the unit and the two medians.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
const (
	ChangeFormat = "  %s %+.1f %%  p=%.3f  %s %s  %.4g -> %.4g\n"
)

// NotReal is the change of benchstat when p >= alpha; Geomean the name of the last row of
// each table.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
const (
	NotReal = "~"
	Geomean = "geomean"
)

// The kinds of a change: Same when the change is smaller than the threshold or not real,
// Slower when the new value is larger, Faster when it is smaller, Added when only the new
// run has the benchmark and Gone when only the baseline has it.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
const (
	Same = iota
	Slower
	Faster
	Added
	Gone
	Kinds
)

// Change is the change of one value of a benchmark: the medians of the baseline and of
// the new run, the change new/old - 1 and the p-value.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
type Change struct {
	Name, Unit string
	Old, New   float64
	Delta, P   float64
	Kind       int
}

// Benchstat runs go tool benchstat -format csv on the files old and cur in the directory
// root (the module of go.mod has the tool) and gives its output.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
func Benchstat(root, old, cur string, alpha float64) ([]byte, error) {
	var (
		buf bytes.Buffer
		//nolint:gosec // the files of the baseline and of the new run
		cmd = exec.CommandContext(context.Background(), "go", "tool", "benchstat",
			"-format=csv", "-alpha="+strconv.FormatFloat(alpha, 'g', -1, 64), old, cur)
	)

	cmd.Dir, cmd.Stdout, cmd.Stderr = root, &buf, io.Discard

	if err := cmd.Run(); err != nil {
		return nil, fmt.Errorf("go tool benchstat: %w", err)
	}

	return buf.Bytes(), nil
}

// ParseTables reads the tables of the units UnitTime and UnitAllocs from data, the output
// of benchstat -format csv, and gives the change of each benchmark. A change is Slower or
// Faster when benchstat shows it (p < alpha) and its size is more than threshold (a
// fraction: 0.05 is 5 %).
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
func ParseTables(data []byte, threshold float64) ([]Change, error) {
	var (
		r       = csv.NewReader(bytes.NewReader(data))
		unit    string
		changes []Change
	)

	r.FieldsPerRecord = -1

	for {
		row, err := r.Read()
		if errors.Is(err, io.EOF) {
			return changes, nil
		}

		if err != nil {
			return nil, fmt.Errorf("read the output of benchstat: %w", err)
		}

		if u, ok := UnitOf(row); ok {
			unit = u
		} else if IsResult(row) && (unit == UnitTime || unit == UnitAllocs) {
			changes = append(changes, ParseRow(row, unit, threshold))
		}
	}
}

// UnitOf gives the unit of the head row of a table (",sec/op,CI,...") and true, or false
// for another row.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
func UnitOf(row []string) (string, bool) {
	if len(row) > ColOldCI && row[ColName] == "" && row[ColOldCI] == "CI" {
		return row[ColOld], true
	}

	return "", false
}

// IsResult tells whether row is the row of a benchmark: not a head row, an empty row, a
// configuration line or the geomean.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
func IsResult(row []string) bool {
	return len(row) > ColOld && row[ColName] != "" && row[ColName] != Geomean
}

// ParseRow gives the change of a row of a table of unit.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
func ParseRow(row []string, unit string, threshold float64) Change {
	var (
		c = Change{
			Name: row[ColName], Unit: unit, Old: 0, New: 0, Delta: 0, P: 1, Kind: Same,
		}
		err error
	)

	if c.Old, err = strconv.ParseFloat(row[ColOld], 64); err != nil {
		c.Kind = Added

		return c
	}

	if len(row) <= ColNew {
		c.Kind = Gone

		return c
	}

	if c.New, err = strconv.ParseFloat(row[ColNew], 64); err != nil {
		c.Kind = Gone

		return c
	}

	if len(row) > ColP {
		p, _, _ := strings.Cut(strings.TrimPrefix(row[ColP], "p="), " ")
		if v, err := strconv.ParseFloat(p, 64); err == nil {
			c.P = v
		}
	}

	c.Delta = Delta(c.Old, c.New)

	if len(row) > ColDelta && row[ColDelta] != NotReal {
		c.Kind = Kind(c.Delta, threshold)
	}

	return c
}

// Delta gives b/a - 1: +Inf when a is 0 and b is not, 0 when both are 0.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
func Delta(a, b float64) float64 {
	if a == 0 {
		if b == 0 {
			return 0
		}

		return math.Inf(1)
	}

	return b/a - 1
}

// Kind gives the kind of a real change delta: Slower, Faster or Same.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
func Kind(delta, threshold float64) int {
	switch {
	case delta > threshold:
		return Slower
	case delta < -threshold:
		return Faster
	default:
		return Same
	}
}

// WriteChanges writes each change that is not Same to out and gives the number of each
// kind.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
func WriteChanges(out io.Writer, changes []Change) [Kinds]int {
	var counts [Kinds]int

	for _, c := range changes {
		counts[c.Kind]++

		switch c.Kind {
		case Slower, Faster:
			_, _ = fmt.Fprintf(out, ChangeFormat, KindWord(c.Kind), c.Delta*Percent,
				c.P, c.Name, c.Unit, c.Old, c.New)
		case Added, Gone:
			_, _ = fmt.Fprintf(out, "  %s: %s %s\n", KindWord(c.Kind), c.Name, c.Unit)
		}
	}

	return counts
}

// KindWord gives the word of a kind in the report.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
func KindWord(kind int) string {
	return [Kinds]string{"same", "slower", "faster", "new", "gone"}[kind]
}
