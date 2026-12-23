package x86

import (
	"bytes"
	"context"
	"fmt"
	"maps"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/gen/internal/core"
)

// Probe is one line of a probe file: the Go text of a candidate of one core instruction
// of a unit, and the machine code that the Go assembler gives for it (nil when it
// rejects it).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Probe struct {
	fn   string
	ins  int
	cand Cand
	text string
	code []byte
}

// ProbeSet is the choice of the Go candidates: the probes, the shapes, and the chosen
// candidate of each core instruction by function.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type ProbeSet struct {
	probes []Probe
	shapes map[string]*Shape
	chosen map[string][]Cand
}

// The lines of a probe file: the header, then two lines for each function.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	ProbeHeaderLines = 1
	ProbeLines       = 2
)

// RejectedProbes gives the index of each function that an error of the Go assembler
// names, by its symbol (main.P12) or by its line (probe.s:27).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func RejectedProbes(stderr string) []int {
	var (
		out  []int
		sym  = regexp.MustCompile(`main\.P(\d+)\b`)
		line = regexp.MustCompile(`probe\.s:(\d+)\)`)
	)

	for l := range strings.SplitSeq(stderr, "\n") {
		if m := sym.FindStringSubmatch(l); m != nil {
			i, _ := strconv.Atoi(m[1])
			out = append(out, i)
		} else if m := line.FindStringSubmatch(l); m != nil {
			n, _ := strconv.Atoi(m[1])
			out = append(out, (n-ProbeHeaderLines-1)/ProbeLines)
		}
	}

	return out
}

// AssembleGo assembles the lines with the Go assembler and gives the machine code of
// each line; a line that the assembler rejects gets nil.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func AssembleGo(ctx context.Context, t *GoTable, dir string, lines []string) ([][]byte, error) {
	if err := core.MakeDir(dir); err != nil {
		return nil, err
	}

	var (
		sfile = filepath.Join(dir, "probe.s")
		args  = []string{
			"-p",
			"main",
			"-I",
			filepath.Join(t.root, "pkg/include"),
			"-o",
			filepath.Join(dir, "probe.o"),
			sfile,
		}
		live = append([]string(nil), lines...)
	)

	for range core.MaxRetries {
		src, err := Render("probe.s.tmpl", live)
		if err != nil {
			return nil, err
		}

		if err := core.WriteFile(sfile, []byte(src)); err != nil {
			return nil, err
		}

		stderr, err := core.RunTool(
			ctx,
			core.GoCommand,
			append([]string{core.GoTool, core.GoAsm, "-e"}, args...)...,
		)
		if err == nil {
			break
		}

		for _, i := range RejectedProbes(stderr) {
			if i >= 0 && i < len(live) {
				live[i] = "// rejected"
			}
		}
	}

	return core.GoCode(ctx, len(lines), args...)
}

// Choose finds for each core instruction of each shape the first candidate whose Go
// machine code is the machine code of the compiler. It gives the chosen candidates by
// function; an instruction with no match has a candidate with no mnemonic.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Choose(
	ctx context.Context, t *GoTable, dir string, shapes map[string]*Shape,
) (map[string][]Cand, error) {
	ps := ProbeSet{probes: ProbesOf(t, shapes), shapes: shapes, chosen: map[string][]Cand{}}

	lines := make([]string, len(ps.probes))
	for i, p := range ps.probes {
		lines[i] = p.text
	}

	code, err := AssembleGo(ctx, t, dir, lines)
	if err != nil {
		return nil, err
	}

	for i := range ps.probes {
		ps.probes[i].code = code[i]
	}

	ps.MatchBytes()

	if err := ps.MatchDecoded(ctx, dir); err != nil {
		return nil, err
	}

	ps.WriteMisses(dir)

	return ps.chosen, nil
}

// ProbesOf gives the probes of every candidate of every core instruction of the shapes
// with machine code, in the order of the function names.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ProbesOf(t *GoTable, shapes map[string]*Shape) []Probe {
	var probes []Probe

	for _, fn := range slices.Sorted(maps.Keys(shapes)) {
		sh := shapes[fn]
		if sh.why != "" || sh.code == nil {
			continue
		}

		for k, ins := range sh.core {
			for _, c := range Cands(ins, t.names, t.known) {
				// The Go assembler rejects a whole function whose PUSH and POP do
				// not
				// balance, without naming a line.
				if !IsStackOp(c.mnem) {
					text := RenderGo(ins, c, Concrete{})
					probes = append(
						probes,
						Probe{
							fn:   fn,
							ins:  k,
							cand: c,
							text: text,
							code: nil,
						},
					)
				}
			}
		}
	}

	return probes
}

// MatchBytes chooses for each core instruction the first candidate with the machine code
// of the compiler.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (ps ProbeSet) MatchBytes() {
	for _, p := range ps.probes {
		sh := ps.shapes[p.fn]
		if ps.chosen[p.fn] == nil {
			ps.chosen[p.fn] = make([]Cand, len(sh.core))
		}

		if ps.chosen[p.fn][p.ins].mnem == "" && p.code != nil &&
			bytes.Equal(p.code, sh.code[p.ins]) {
			ps.chosen[p.fn][p.ins] = p.cand
		}
	}
}

// WriteMisses writes misses.txt in the directory: each core instruction with no Go
// form, the machine code of the compiler, and each candidate with its Go machine code.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (ps ProbeSet) WriteMisses(dir string) {
	var b strings.Builder

	for _, p := range ps.probes {
		if ps.chosen[p.fn][p.ins].mnem != "" {
			continue
		}

		sh := ps.shapes[p.fn]
		fmt.Fprintf(&b, "%s %d %-40s %x | %-40s %x\n",
			p.fn, p.ins, sh.core[p.ins].text, sh.code[p.ins], p.text, p.code)
	}

	_ = core.WriteFile(filepath.Join(dir, "misses.txt"), []byte(b.String()))
}

// MatchDecoded chooses, for the instructions that no candidate matches byte for byte,
// the first candidate whose machine code objdump decodes to the same text as the code
// of the compiler: another encoding of the same instruction (a move with the operands
// swapped, a VEX form with three bytes).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (ps ProbeSet) MatchDecoded(ctx context.Context, dir string) error {
	codes, refAt, candAt := ps.Unmatched()

	texts, err := DecodeAll(ctx, dir, codes)
	if err != nil {
		return err
	}

	for i, p := range ps.probes {
		k, ok := candAt[i]
		ref := texts[refAt[p.fn+"/"+strconv.Itoa(p.ins)]]

		if ok && ps.chosen[p.fn][p.ins].mnem == "" && ref != "" && texts[k] == ref {
			ps.chosen[p.fn][p.ins] = p.cand
		}
	}

	return nil
}

// Unmatched gives the machine codes to decode for the instructions without a match: the
// code of the compiler of each instruction and the Go code of each of its candidates,
// with the index of the code of each instruction ("fn/k") and of each probe.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (ps ProbeSet) Unmatched() ([][]byte, map[string]int, map[int]int) {
	var (
		codes  [][]byte
		refAt  = map[string]int{}
		candAt = map[int]int{}
	)

	for i, p := range ps.probes {
		if ps.chosen[p.fn][p.ins].mnem != "" || p.code == nil {
			continue
		}

		key := p.fn + "/" + strconv.Itoa(p.ins)
		if _, ok := refAt[key]; !ok {
			refAt[key] = len(codes)
			codes = append(codes, ps.shapes[p.fn].code[p.ins])
		}

		candAt[i] = len(codes)
		codes = append(codes, p.code)
	}

	return codes, refAt, candAt
}

// DecodeAll gives the text that objdump decodes for each machine code, with the .s
// suffix of a swapped encoding removed.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func DecodeAll(ctx context.Context, dir string, codes [][]byte) ([]string, error) {
	var (
		blob []byte
		at   = map[int]int{}
		out  = make([]string, len(codes))
	)

	for i, c := range codes {
		at[len(blob)] = i
		blob = append(blob, c...)
	}

	bin := filepath.Join(dir, "decode.bin")
	if err := core.WriteFile(bin, blob); err != nil {
		return nil, err
	}

	dump, err := core.RunOutput(ctx, "objdump", "-D", "-b", "binary", "-m", "i386:x86-64",
		"-M", "intel", "--insn-width=16", bin)
	if err != nil {
		return nil, err
	}

	re := regexp.MustCompile(`^\s*([0-9a-f]+):\t[0-9a-f ]+\t(.*)$`)
	for line := range strings.SplitSeq(dump, "\n") {
		m := re.FindStringSubmatch(line)
		if m == nil {
			continue
		}

		off, _ := strconv.ParseInt(m[1], 16, 64)
		if i, ok := at[int(off)]; ok {
			mnem, rest, _ := strings.Cut(strings.TrimSpace(m[2]), " ")
			out[i] = strings.TrimSuffix(mnem, ".s") + " " + strings.TrimSpace(rest)
		}
	}

	return out, nil
}

// IsStackOp tells whether a Go mnemonic pushes or pops (PUSHQ, POPFQ; not POPCNT).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IsStackOp(mnem string) bool {
	return strings.HasPrefix(mnem, "PUSH") ||
		strings.HasPrefix(mnem, "POP") && !strings.HasPrefix(mnem, "POPCNT")
}
