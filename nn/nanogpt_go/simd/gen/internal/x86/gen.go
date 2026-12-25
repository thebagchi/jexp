package x86

import (
	"context"
	"fmt"
	"io"
	"maps"
	"path/filepath"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/gen/internal/core"
)

// Gen is one run of the generator: the options, the log, and what the stages found: the
// intrinsics, the units, their shapes, the Go candidates chosen for their core instructions,
// the table of Go mnemonics, and the macro names already taken.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 00:17: Fix the SIMD generator and remove the Intel and Arm descriptions
type Gen struct {
	o      core.Options
	log    io.Writer
	all    []*Intrinsic
	units  []*Unit
	shapes map[string]*Shape
	chosen map[string][]Cand
	table  *GoTable
	seen   map[string]bool
}

// NewGen gives a run of the generator with the options.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 00:17: Fix the SIMD generator and remove the Intel and Arm descriptions
func NewGen(log io.Writer, o core.Options) *Gen {
	return &Gen{
		o: o, log: log, all: nil, units: nil, shapes: map[string]*Shape{}, chosen: nil,
		table: nil, seen: map[string]bool{},
	}
}

// Analyze compiles the units, finds their shapes and the Go form of their instructions.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 00:17: Fix the SIMD generator and remove the Intel and Arm descriptions
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-25 15:30: compile again the units whose code drops a parameter
func (g *Gen) Analyze(ctx context.Context) error {
	all, err := LoadIntel(g.o.Intel())
	if err != nil {
		return err
	}

	g.all, g.units = all, UnitsOf(all)
	_, _ = fmt.Fprintf(g.log, "intel: %d intrinsics, %d units\n", len(all), len(g.units))

	var (
		code = g.Compile(ctx, "narrow", g.units)
		wide = g.Widen()
	)
	maps.Copy(code, g.Compile(ctx, "wide", wide))
	_, _ = fmt.Fprintf(g.log, "intel: %d units compiled with more features\n", len(wide))
	maps.Copy(code, g.RetryDropped(ctx))
	Report(g.log, g.units, code)

	if g.table, err = LoadGoTable(ctx, g.o.Work()); err != nil {
		return err
	}

	if err := FillCode(
		ctx,
		g.o.Zig(),
		filepath.Join(g.o.Work(), "fill"),
		g.shapes,
	); err != nil {
		return err
	}

	if g.chosen, err = Choose(
		ctx,
		g.table,
		filepath.Join(g.o.Work(), "probe"),
		g.shapes,
	); err != nil {
		return err
	}

	ReportChoice(g.log, g.units, g.shapes, g.chosen)
	ReportMasks(g.log, g.units, g.shapes)
	g.CheckFeatures(ctx)
	g.Debug()

	return nil
}

// Compile compiles the units and their other C functions in a part of the work directory,
// and finds the shapes of the units. It gives the code of each function.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
func (g *Gen) Compile(ctx context.Context, part string, units []*Unit) map[string]*Compiled {
	var (
		alts = AltUnits(units)
		all  = make([]*Unit, 0, len(units)+len(alts))
	)

	all = append(all, units...)
	for _, a := range alts {
		all = append(all, a.unit)
	}

	code := CompileAll(ctx, filepath.Join(g.o.Work(), part), all)

	for _, u := range units {
		if c := code[u.fn]; c != nil && c.err == "" {
			sh := ShapeOf(u, c)
			g.shapes[u.fn] = &sh
		}
	}

	PickAlts(g.log, alts, code, g.shapes)

	return code
}

// Widen gives the units that have no macro shape, with the options of their family in place
// of the options of the Intel data.
//
// Revisions:
//   - 2026-12-18 00:17: initial creation
func (g *Gen) Widen() []*Unit {
	var wide []*Unit

	for _, u := range g.units {
		if sh := g.shapes[u.fn]; sh != nil && sh.why == "" {
			continue
		}

		u.flags = FlagsOf(u.in, u.variant, WideFlags(u.in, u.variant))
		delete(g.shapes, u.fn)

		wide = append(wide, u)
	}

	return wide
}

// Macros gives the macros of the units with their checks, in the order of the units:
// a Go macro when every core instruction has a Go form, else a BYTE macro.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (g *Gen) Macros(ctx context.Context) ([]MacroCheck, error) {
	var checks []MacroCheck

	for _, u := range g.units {
		// The Intel data lists a few intrinsics twice in one header.
		if sh := g.shapes[u.fn]; sh != nil && Complete(g.chosen[u.fn]) &&
			!g.seen[MacroName(u)] {
			g.seen[MacroName(u)] = true
			checks = append(checks, CheckOf(MacroOf(u, sh, g.chosen[u.fn]), sh))
		}
	}

	byteChecks, err := g.ByteMacros(ctx)
	if err != nil {
		return nil, err
	}

	checks = append(checks, byteChecks...)
	SortChecks(checks, g.units)

	return checks, nil
}

// Write writes the headers into intel/internal, checks every macro with the Go assembler,
// and writes the headers again with only the macros that pass, and the calls of the macros
// next to them. It also writes the list of the intrinsics without a macro.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-18 00:17: Fix the SIMD generator and remove the Intel and Arm descriptions
func (g *Gen) Write(ctx context.Context, checks []MacroCheck) error {
	var (
		dir     = filepath.Join(g.o.Out(), "intel", "internal")
		version = IntelVersion(g.o.Intel())
	)

	if err := WriteHeaders(dir, version, MacrosOf(checks)); err != nil {
		return err
	}

	bad, err := g.RunChecks(ctx, dir, checks)
	if err != nil {
		return err
	}

	maps.Copy(bad, BadMaskMoves(checks))
	ReportChecks(g.log, filepath.Join(g.o.Work(), "check", "failures.txt"), bad)

	var good []MacroCheck

	for _, c := range checks {
		if _, failed := bad[c.macro.name]; !failed {
			good = append(good, c)
		}
	}

	if err := WriteHeaders(dir, version, MacrosOf(good)); err != nil {
		return err
	}

	if err := g.WriteSkipped(filepath.Dir(dir), good, bad); err != nil {
		return err
	}

	return WriteCalls(dir, good)
}

// Debug writes the shape, the candidates and the choice of each unit of the intrinsic
// that the -debug flag names.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (g *Gen) Debug() {
	for _, u := range g.units {
		sh := g.shapes[u.fn]
		if g.o.Debug() == "" || u.in.name != g.o.Debug() || sh == nil {
			continue
		}

		_, _ = fmt.Fprintf(g.log, "%s %s %s why=%q result=%v holders=%v\n",
			u.fn, u.in.name, u.variant, sh.why, sh.result, sh.holders)

		for k, ins := range sh.core {
			_, _ = fmt.Fprintf(g.log, "  %-40s %x\n", ins.text, ShapeCode(sh, k))

			for _, c := range Cands(ins, g.table.names, g.table.known) {
				_, _ = fmt.Fprintf(
					g.log,
					"     %s\n",
					RenderGo(ins, c, Concrete{}),
				)
			}

			if k < len(g.chosen[u.fn]) {
				_, _ = fmt.Fprintf(g.log, "     chosen %+v\n", g.chosen[u.fn][k])
			}
		}
	}
}

// Intel writes the macros of the Intel intrinsics, unless -goonly, and their Go
// equivalents.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (g *Gen) Intel(ctx context.Context) error {
	if !g.o.GoOnly() {
		if err := g.Analyze(ctx); err != nil {
			return err
		}

		checks, err := g.Macros(ctx)
		if err != nil {
			return err
		}

		if err := g.Write(ctx, checks); err != nil {
			return err
		}
	}

	return g.WriteGo(ctx)
}
