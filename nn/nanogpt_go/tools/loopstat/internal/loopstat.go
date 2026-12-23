package internal

import (
	"bytes"
	"context"
	"debug/elf"
	"debug/macho"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"regexp"
	"slices"
	"strconv"
	"strings"
)

// The exit codes: ExitOK when the report is written, ExitError when a command or a file
// fails.
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
const (
	ExitOK    = 0
	ExitError = 2
)

// The defaults: the 5 functions with the most samples, and the functions and the loops
// with at least 1 % of the time.
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
const (
	DefaultTop = 5
	DefaultMin = 1
)

// The errors: ErrInput is the error of a run without the input (-disasm, or -bin and
// -prof).
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
var (
	ErrInput = errors.New("give -disasm, or -bin and -prof")
)

// Options is what the command line asks. Disasm is a file with the output of go tool pprof
// -disasm (in place of running pprof with Bin and Prof); Bin alone with it decodes the
// WORD instructions. Func is a regexp of the functions; Min a percentage of the total.
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
type Options struct {
	Bin    string
	Prof   string
	Disasm string
	Func   string
	Top    int
	Min    float64
	Show   bool
}

// DefaultOptions gives the options of a run without flags.
//
//	opt := DefaultOptions()
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func DefaultOptions() Options {
	return Options{
		Bin:    "",
		Prof:   "",
		Disasm: "",
		Func:   ".",
		Top:    DefaultTop,
		Min:    DefaultMin,
		Show:   false,
	}
}

// Run writes the report of the hot loops to out and gives the exit code.
//
//	os.Exit(Run(os.Stdout, opt))
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
//   - 2026-12-23 06:55: rename tools/hotloops to tools/loopstat
func Run(out io.Writer, o Options) int {
	d, err := ReadDisasm(o)
	if err == nil {
		err = Report(out, d, o)
	}

	if err != nil {
		_, _ = fmt.Fprintln(os.Stderr, "loopstat:", err)

		return ExitError
	}

	return ExitOK
}

// ReadDisasm reads the file o.Disasm, or runs go tool pprof -disasm with o.Bin and o.Prof.
//
//	d, err := ReadDisasm(opt)
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func ReadDisasm(o Options) (Disasm, error) {
	var none Disasm

	if o.Disasm != "" {
		text, err := os.ReadFile(o.Disasm)
		if err != nil {
			return none, fmt.Errorf("read the disassembly: %w", err)
		}

		return ParseDisasm(bytes.NewReader(text))
	}

	if o.Bin == "" || o.Prof == "" {
		return none, ErrInput
	}

	text, err := GoTool("pprof", "-disasm="+o.Func, o.Bin, o.Prof)
	if err != nil {
		return none, err
	}

	return ParseDisasm(bytes.NewReader(text))
}

// GoTool runs go tool with args and gives its output.
//
//	text, err := GoTool("objdump", "-s", "Dot4", "/tmp/x.test")
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func GoTool(args ...string) ([]byte, error) {
	var (
		buf, msg bytes.Buffer
		//nolint:gosec // the arguments come from the command line of the developer
		cmd = exec.CommandContext(context.Background(), "go",
			append([]string{"tool"}, args...)...)
	)

	cmd.Stdout, cmd.Stderr = &buf, &msg

	if err := cmd.Run(); err != nil {
		return nil, fmt.Errorf("go tool %s: %w: %s", args[0], err, msg.String())
	}

	return buf.Bytes(), nil
}

// IsAMD64 tells if the binary is for amd64 (ELF or Mach-O); false when it cannot read it.
//
//	IsAMD64("/tmp/x.test")
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func IsAMD64(bin string) bool {
	if f, err := elf.Open(bin); err == nil {
		machine := f.Machine
		_ = f.Close()

		return machine == elf.EM_X86_64
	}

	if f, err := macho.Open(bin); err == nil {
		cpu := f.Cpu
		_ = f.Close()

		return cpu == macho.CpuAmd64
	}

	return false
}

// DecodeFuncs reads the words of the "?" instructions of funcs with go tool objdump and
// puts the text of DecodeWord in their place.
//
//	err := DecodeFuncs(funcs, "/tmp/x.test")
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func DecodeFuncs(funcs []Func, bin string) error {
	var names []string

	for _, f := range funcs {
		if slices.ContainsFunc(f.Insts, IsUnknown) {
			names = append(names, regexp.QuoteMeta(f.Name))
		}
	}

	if len(names) == 0 {
		return nil
	}

	text, err := GoTool("objdump", "-s", "^("+strings.Join(names, "|")+")$", bin)
	if err != nil {
		return err
	}

	words := ParseObjdump(text)

	for i := range funcs {
		DecodeInsts(funcs[i].Insts, words)
	}

	return nil
}

// IsUnknown tells if the disassembler could not decode in.
//
//	IsUnknown(Inst{Text: "?"}) // true
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func IsUnknown(in Inst) bool {
	return in.Text == UnknownText
}

// ParseObjdump gives the word at each address of the output of go tool objdump (lines
// "file:line 0xaddr hex text"); it keeps only the words of 4 bytes.
//
//	words := ParseObjdump(text)
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func ParseObjdump(text []byte) map[uint64]uint32 {
	words := map[uint64]uint32{}

	for line := range strings.Lines(string(text)) {
		fields := strings.Fields(line)
		if len(fields) < ObjdumpFields || !strings.HasPrefix(fields[1], HexPrefix) {
			continue
		}

		addr, err := strconv.ParseUint(fields[1][len(HexPrefix):], HexBase, AddrBits)
		if err != nil {
			continue
		}

		if w, err := strconv.ParseUint(fields[2], HexBase, WordBits); err == nil {
			words[addr] = uint32(w)
		}
	}

	return words
}

// DecodeInsts puts the text of DecodeWord in place of each "?" instruction that has a
// known word.
//
//	DecodeInsts(f.Insts, words)
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func DecodeInsts(insts []Inst, words map[uint64]uint32) {
	for i, in := range insts {
		if !IsUnknown(in) {
			continue
		}

		if text, ok := DecodeWord(words[in.Addr]); ok {
			insts[i].Text, insts[i].Word = text, true
		}
	}
}
