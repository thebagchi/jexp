package core

import (
	"fmt"
	"io"
	"sort"
	"strings"
)

// FirstWords gives the first words of a reason, so that reasons group.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FirstWords(s string) string {
	f := strings.Fields(s)
	if len(f) > ReasonWords {
		f = f[:ReasonWords]
	}

	return strings.Join(f, " ")
}

// ReasonWords is the number of words of a reason that the report groups by.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	ReasonWords = 6
)

// PrintCounts writes the counts, the largest first, up to ReportLines lines.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func PrintCounts(log io.Writer, counts map[string]int) {
	keys := make([]string, 0, len(counts))
	for k := range counts {
		keys = append(keys, k)
	}

	sort.Slice(keys, func(i, j int) bool {
		return counts[keys[i]] > counts[keys[j]]
	})

	for i, k := range keys {
		if i == ReportLines {
			break
		}

		_, _ = fmt.Fprintf(log, "%6d %s\n", counts[k], k)
	}
}

// ReportLines is the number of lines of a count list in the report.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	ReportLines = 40
)
