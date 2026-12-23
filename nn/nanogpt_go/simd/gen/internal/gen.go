package internal

import (
	"context"
	"io"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/gen/internal/arm"
	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/gen/internal/arm/asl"
	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/gen/internal/core"
	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/gen/internal/x86"
)

// Generate writes the reference for the options, and the includes of the reference for
// the kernels of simd/algo.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Generate(ctx context.Context, log io.Writer, o core.Options) error {
	o, err := Prepare(ctx, log, o)
	if err != nil {
		return err
	}

	if o.ISA() == core.ISAArm || o.ISA() == core.ISAAll {
		if err := NEON(ctx, o, log); err != nil {
			return err
		}
	}

	if o.ISA() == core.ISAIntel || o.ISA() == core.ISAAll {
		if err := x86.NewGen(log, o).Intel(ctx); err != nil {
			return err
		}
	}

	return core.WriteAlgoHeaders(o.Out())
}

// Prepare downloads the data files that are not there, checks that the tools of the run
// are there, and gives the options with the zig command, which it downloads when -zig is
// not set and the PATH has no zig of the generator's release.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Prepare(ctx context.Context, log io.Writer, o core.Options) (core.Options, error) {
	if err := core.FetchData(ctx, log, o); err != nil {
		return o, err
	}

	if err := core.NeedTools(core.RunTools(o)...); err != nil {
		return o, err
	}

	if o.GoOnly() || o.Zig() != "" {
		return o, nil
	}

	zig, err := core.FindZig(ctx, log)
	if err != nil {
		return o, err
	}

	return o.WithZig(zig), nil
}

// NEON writes the macros of the NEON intrinsics, unless -goonly, and their Go equivalents.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NEON(ctx context.Context, o core.Options, log io.Writer) error {
	if !o.GoOnly() {
		if err := arm.Arm(ctx, o, log); err != nil {
			return err
		}
	}

	return asl.ArmGo(o, log)
}
