// Package core holds what the stages of the generator share: the options, the files and
// errors, the external tools (zig, the C compilers, the Go assembler), the templates, and
// the views of the headers and calls.
//
// No benchmark: a tool of the developers, not a part of the models.
package core

import (
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
)

// The values of the -isa flag: the Intel intrinsics, the NEON intrinsics, or both.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	ISAIntel = "intel"
	ISAArm   = "arm"
	ISAAll   = "all"
)

// Options is the command line of the generator.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Options struct {
	intel  string
	arm    string
	ops    string
	out    string
	work   string
	zig    string
	debug  string
	isa    string
	goOnly bool
	hwtest bool
	armhw  string
}

// ParseOptions reads the options from the arguments of the command line. It writes the
// usage to errOut when the arguments are wrong.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ParseOptions(errOut io.Writer, args []string) (Options, error) {
	fs := flag.NewFlagSet("gen", flag.ContinueOnError)
	fs.SetOutput(errOut)

	o := Options{
		intel: "", arm: "", ops: "", out: "", work: "", zig: "", debug: "", goOnly: false,
		hwtest: false, isa: "", armhw: "",
	}
	fs.StringVar(
		&o.intel,
		"intel",
		"simd/gen/data/intel.xml",
		"data file of the Intel Intrinsics Guide",
	)
	fs.StringVar(&o.arm, "arm", "simd/gen/data/arm.json", "intrinsics data file of Arm")
	fs.StringVar(&o.ops, "armops", "simd/gen/data/armops.json", "operations data file of Arm")
	fs.StringVar(&o.out, "out", "simd/arch", "directory of the generated packages (simd/arch)")
	fs.StringVar(&o.work, "work", filepath.Join(os.TempDir(), "simdgen"), "work directory")
	fs.StringVar(
		&o.zig,
		"zig",
		"",
		"zig command, the reference assembler (default: zig "+ZigVersion+", downloaded)",
	)

	fs.StringVar(&o.debug, "debug", "", "print the shape of the intrinsics with this name")
	fs.BoolVar(&o.goOnly, "goonly", false, "write only the Go equivalents, not the macros")
	fs.BoolVar(&o.hwtest, "hwtest", false, "compare the Go equivalents with this CPU (gcc-13)")
	fs.StringVar(&o.armhw, "armhw", "", "write the hardware test of NEON into this directory")
	fs.StringVar(&o.isa, "isa", ISAAll, "the intrinsics to generate: intel, arm or all")

	if err := fs.Parse(args); err != nil {
		return o, fmt.Errorf("%w: %w", ErrUsage, err)
	}

	return o, nil
}

// Intel gives the data file of the Intel Intrinsics Guide.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o Options) Intel() string {
	return o.intel
}

// Arm gives the intrinsics data file of Arm.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o Options) Arm() string {
	return o.arm
}

// Ops gives the operations data file of Arm.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o Options) Ops() string {
	return o.ops
}

// Out gives the directory of the generated packages.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o Options) Out() string {
	return o.out
}

// Work gives the work directory.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o Options) Work() string {
	return o.work
}

// Zig gives the zig command.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o Options) Zig() string {
	return o.zig
}

// Debug gives the name of the intrinsics whose shape is printed.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o Options) Debug() string {
	return o.debug
}

// ISA gives the intrinsics to generate: intel, arm or all.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o Options) ISA() string {
	return o.isa
}

// GoOnly gives whether to write only the Go equivalents.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o Options) GoOnly() bool {
	return o.goOnly
}

// HwTest gives whether to compare the Go equivalents with this CPU.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o Options) HwTest() bool {
	return o.hwtest
}

// ArmHw gives the directory of the hardware test of NEON, or "".
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o Options) ArmHw() string {
	return o.armhw
}

// WithZig gives the options with the zig command zig.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (o Options) WithZig(zig string) Options {
	o.zig = zig

	return o
}
