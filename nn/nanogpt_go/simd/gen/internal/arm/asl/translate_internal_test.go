package asl

import (
	"testing"
)

// TestTranslateAll translates every NEON operation of the Arm data.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func TestTranslateAll(t *testing.T) {
	t.Parallel()

	ops, err := LoadArmOpsText("../../../data/armops.json")
	if err != nil {
		t.Skip(err)
	}

	_, errs := ArmGoSource(ops)
	for _, e := range errs {
		t.Error(e)
	}
}
