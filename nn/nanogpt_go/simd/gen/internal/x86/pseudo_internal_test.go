package x86

import (
	"sort"
	"testing"
)

// TestParsePseudo parses the operation of every intrinsic of the Intel data and reports
// the ones that fail.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func TestParsePseudo(t *testing.T) {
	t.Parallel()

	all, err := LoadIntel("../../data/intel.xml")
	if err != nil {
		t.Skip(err)
	}

	var (
		total  int
		failed []string
	)

	for _, in := range all {
		if in.tech == "SVML" || in.op == "" {
			continue
		}

		total++

		if _, err := ParsePseudo(in.op); err != nil {
			failed = append(failed, in.name+": "+err.Error())
		}
	}

	sort.Strings(failed)

	for i, f := range failed {
		if i < PseudoReportLines {
			t.Log(f)
		}
	}

	t.Logf("parsed %d of %d operations", total-len(failed), total)
}

// PseudoReportLines is the number of failures that the test shows.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	PseudoReportLines = 60
)
