// Package internal is the code of the command loopstat. It reads the output of go tool
// pprof -disasm (disasm.go), finds the loops of each function and counts the kinds of
// their instructions (loops.go, inst.go), decodes the WORD instructions of arm64 (word.go),
// runs go tool pprof and go tool objdump (loopstat.go) and writes the report (report.go).
//
// No benchmark: a tool of the developers, not a part of the models.
package internal

import (
	"bufio"
	"fmt"
	"io"
	"regexp"
	"strconv"
	"strings"
	"time"
)

// Inst is one instruction of the disassembly: its address, the CPU time of the samples at
// the address, the text in the syntax of the Go assembler, and the source line. Word tells
// that DecodeWord made the text (the disassembler showed "?").
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
type Inst struct {
	Addr   uint64
	Flat   time.Duration
	Text   string
	Source string
	Word   bool
}

// Func is one function (ROUTINE) of the disassembly with the sum of the time of its
// instructions.
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
type Func struct {
	Name  string
	Flat  time.Duration
	Insts []Inst
}

// Disasm is the parsed output of go tool pprof -disasm: the total time of the profile and
// each function that has samples.
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
type Disasm struct {
	Total time.Duration
	Funcs []Func
}

// The parts of the output of go tool pprof -disasm. An instruction line is
// "flat cum addr: text ;source".
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
const (
	TotalPrefix   = "Total: "
	RoutinePrefix = "ROUTINE ======================== "
	InstPattern   = `^\s*(\S+)\s+\S+\s+([0-9a-f]+): (.*?)\s*(?:;(.*))?$`
	NoSamples     = "."
	HexBase       = 16
	AddrBits      = 64
	ObjdumpFields = 3
)

// ParseDisasm reads the output of go tool pprof -disasm.
//
//	d, err := ParseDisasm(strings.NewReader(text))
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func ParseDisasm(r io.Reader) (Disasm, error) {
	var (
		d    Disasm
		inst = regexp.MustCompile(InstPattern)
		scan = bufio.NewScanner(r)
	)

	for scan.Scan() {
		line := scan.Text()

		switch {
		case strings.HasPrefix(line, TotalPrefix):
			t, err := ParseTime(strings.TrimPrefix(line, TotalPrefix))
			if err != nil {
				return d, err
			}

			d.Total = t
		case strings.HasPrefix(line, RoutinePrefix):
			name := strings.TrimPrefix(line, RoutinePrefix)
			d.Funcs = append(d.Funcs, Func{Name: name, Flat: 0, Insts: nil})
		default:
			if err := AddInst(&d, inst.FindStringSubmatch(line)); err != nil {
				return d, fmt.Errorf("%w: %q", err, line)
			}
		}
	}

	if err := scan.Err(); err != nil {
		return d, fmt.Errorf("read the disassembly: %w", err)
	}

	return d, nil
}

// AddInst adds the instruction of a matched line (nil when the line is no instruction) to
// the last function of d.
//
//	err := AddInst(&d, re.FindStringSubmatch(line))
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func AddInst(d *Disasm, m []string) error {
	if m == nil || len(d.Funcs) == 0 {
		return nil
	}

	f := &d.Funcs[len(d.Funcs)-1]

	flat, err := ParseTime(m[1])
	if err != nil {
		return err
	}

	addr, err := strconv.ParseUint(m[2], HexBase, AddrBits)
	if err != nil {
		return fmt.Errorf("address: %w", err)
	}

	source := ""
	if fields := strings.Fields(m[4]); len(fields) > 0 {
		source = fields[len(fields)-1]
	}

	f.Flat += flat
	f.Insts = append(f.Insts, Inst{
		Addr:   addr,
		Flat:   flat,
		Text:   m[3],
		Source: source,
		Word:   false,
	})

	return nil
}

// ParseTime reads a time of pprof: "." (no samples), "10ms", "1.20s", "2.50mins", "1hrs".
//
//	t, err := ParseTime("890ms") // 890 * time.Millisecond
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func ParseTime(s string) (time.Duration, error) {
	if s == NoSamples {
		return 0, nil
	}

	s = strings.TrimSuffix(strings.TrimSuffix(s, "rs"), "ins")

	t, err := time.ParseDuration(s)
	if err != nil {
		return 0, fmt.Errorf("not a CPU time of pprof: %w", err)
	}

	return t, nil
}
