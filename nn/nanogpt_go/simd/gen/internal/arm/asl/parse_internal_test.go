package asl

import (
	"testing"
)

// TestParseAslAll parses the ASL of every operation of the Arm data.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func TestParseAslAll(t *testing.T) {
	t.Parallel()

	ops, err := LoadArmOpsText("../../../data/armops.json")
	if err != nil {
		t.Skip(err)
	}

	bad := 0

	for id, text := range ops {
		if _, err := ParseAsl(text); err != nil {
			bad++

			t.Errorf("%s: %v", id, err)
		}
	}

	t.Logf("%d of %d fail", bad, len(ops))
}
