package x86

import (
	"context"
	"fmt"
	"io"
	"path/filepath"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/gen/internal/core"
)

// Gen is one run of the generator: the options, the log, and what the stages found:
// the units, their shapes, the Go candidates chosen for their core instructions, the
// table of Go mnemonics, and the macro names already taken.
type Gen struct {
	o      core.Options
	log    io.Writer
	units  []*Unit
	shapes map[string]*Shape
	chosen map[string][]Cand
	table  *GoTable
	seen   map[string]bool
}

// NewGen gives a run of the generator with the options.
func NewGen(log io.Writer, o core.Options) *Gen {
	return &Gen{
		o: o, log: log, units: nil, shapes: map[string]*Shape{}, chosen: nil, table: nil,
		seen: map[string]bool{},
	}
}

// Analyze compiles the units, finds their shapes and the Go form of their instructions.
func (g *Gen) Analyze(ctx context.Context) error {
	all, err := LoadIntel(g.o.Intel())
	if err != nil {
		return err
	}

	g.units = UnitsOf(all)
	_, _ = fmt.Fprintf(g.log, "intel: %d intrinsics, %d units\n", len(all), len(g.units))

	alts := AltUnits(g.units)

	units := make([]*Unit, 0, len(g.units)+len(alts))
	units = append(units, g.units...)

	for _, a := range alts {
		units = append(units, a.unit)
	}

	code := CompileAll(ctx, g.o.Work(), units)
	Report(g.log, g.units, code)

	if g.table, err = LoadGoTable(ctx, g.o.Work()); err != nil {
		return err
	}

	for _, u := range g.units {
		if c := code[u.fn]; c != nil && c.err == "" {
			sh := ShapeOf(u, c)
			g.shapes[u.fn] = &sh
		}
	}

	PickAlts(g.log, alts, code, g.shapes)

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
	g.Debug()

	return nil
}

// Macros gives the macros of the units with their checks, in the order of the units:
// a Go macro when every core instruction has a Go form, else a BYTE macro.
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
// next to them.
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

	return WriteCalls(dir, good)
}

// Debug writes the shape, the candidates and the choice of each unit of the intrinsic
// that the -debug flag names.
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
