package arm

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/gen/internal/core"
)

// The CPUs of the reference assembler: Armv8.0-A with NEON, and Armv9.5-A with every
// extension that a NEON intrinsic uses.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	BaseCPU = "-mcpu=generic"
	FullCPU = "-mcpu=generic+v9_5a+fullfp16+dotprod+i8mm+sha3+sm4+aes+sha2+fp16fml+bf16" +
		"+rcpc+rcpc3+lut+fp8+faminmax+rdm+jsconv+complxnum+fp8dot2+fp8dot4+fp8fma+fprcvt" +
		"+f16f32dot+f16f32mm+f16mm+f8f16mm+f8f32mm+crc"
	Target  = "aarch64-linux"
	InsSize = 4
	GOARCH  = "arm64"
)

// ErrRe matches an error of the reference assembler: the line and the message.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
var (
	ErrRe = regexp.MustCompile(`arm\.s:(\d+):\d+: error: (.*)`)
)

// FirstLine is the line of the first instruction in the file of the reference
// assembler, after the line of .text.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	FirstLine = 2
)

// ZigRun is one run of the reference assembler: the zig command, the work directory and
// the CPU.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type ZigRun struct {
	zig string
	dir string
	cpu string
}

// ZigArm assembles each line with zig cc for the CPU of the run, and gives the machine
// code of each line and the error of each line that the assembler rejects (whose code is
// nil).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ZigArm(ctx context.Context, r ZigRun, lines []string) ([][]byte, []string, error) {
	if err := core.MakeDir(r.dir); err != nil {
		return nil, nil, err
	}

	errs, err := ZigAssemble(ctx, r, lines)
	if err != nil {
		return nil, nil, err
	}

	code, err := ZigCode(ctx, r, len(lines))
	if err != nil {
		return nil, nil, err
	}

	out := make([][]byte, len(lines))
	for i := range lines {
		if errs[i] == "" {
			out[i] = code[InsSize*i : InsSize*(i+1)]
		}
	}

	return out, errs, nil
}

// ZigAssemble assembles the lines into arm.o of the work directory, with a word of zeros
// in place of each line that the assembler rejects, and gives the error of each line.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ZigAssemble(ctx context.Context, r ZigRun, lines []string) ([]string, error) {
	var (
		src  = filepath.Join(r.dir, "arm.s")
		obj  = filepath.Join(r.dir, "arm.o")
		errs = make([]string, len(lines))
		text = append([]string(nil), lines...)
	)

	for range core.MaxRetries {
		body := ".text\n " + strings.Join(text, "\n ") + "\n"
		if err := core.WriteFile(src, []byte(body)); err != nil {
			return nil, err
		}

		stderr, err := core.RunTool(
			ctx, r.zig, "cc", "-target", Target, r.cpu, "-c", src, "-o", obj,
		)
		if err == nil {
			break
		}

		if !RejectArm(stderr, text, errs) {
			return nil, fmt.Errorf("zig cc: %w: %s", err, core.FirstLine(stderr))
		}
	}

	return errs, nil
}

// ZigCode gives the machine code of arm.o of the work directory, which must have n
// instructions.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ZigCode(ctx context.Context, r ZigRun, n int) ([]byte, error) {
	var (
		obj = filepath.Join(r.dir, "arm.o")
		bin = filepath.Join(r.dir, "arm.bin")
	)

	_, err := core.RunTool(ctx, r.zig, "objcopy", "-O", "binary", "-j", ".text", obj, bin)
	if err != nil {
		return nil, err
	}

	code, err := core.ReadFile(bin)
	if err != nil {
		return nil, err
	}

	if len(code) != InsSize*n {
		return nil, fmt.Errorf("%w: %d bytes for %d lines", core.ErrTool, len(code), n)
	}

	return code, nil
}

// RejectArm records the errors of stderr by line, puts a word of zeros in place of each
// line that has one, and tells whether it found any.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func RejectArm(stderr string, text, errs []string) bool {
	found := false

	for _, m := range ErrRe.FindAllStringSubmatch(stderr, -1) {
		n, _ := strconv.Atoi(m[1])

		at := n - FirstLine
		if at < 0 || at >= len(text) {
			continue
		}

		if errs[at] == "" {
			errs[at] = m[2]
		}

		text[at] = ".inst 0"
		found = true
	}

	return found
}

// GoArm assembles each line in a function of its own with the Go assembler for arm64,
// with the headers of include, and gives the machine code of each line (nil when the
// assembler rejects it).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func GoArm(ctx context.Context, dir, include string, lines []string) ([][]byte, error) {
	if err := core.MakeDir(dir); err != nil {
		return nil, err
	}

	var src strings.Builder

	src.WriteString("#include \"textflag.h\"\n")

	if include != "" {
		headers, err := core.Glob(filepath.Join(include, "*.h"))
		if err != nil {
			return nil, err
		}

		for _, h := range headers {
			src.WriteString("#include \"" + filepath.Base(h) + "\"\n")
		}
	}

	for i, l := range lines {
		src.WriteString(
			"TEXT ·P" + strconv.Itoa(i) + "(SB), NOSPLIT|NOFRAME, $0\n\t" + l + "\n",
		)
	}

	sfile := filepath.Join(dir, "calls.s")
	if err := core.WriteFile(sfile, []byte(src.String())); err != nil {
		return nil, err
	}

	restore, err := SetGOARCH(GOARCH)
	if err != nil {
		return nil, err
	}
	defer restore()

	return core.AssembleFile(ctx, sfile, Or(include, dir), len(lines))
}

// SetGOARCH sets GOARCH for the go commands that the generator runs, and gives the
// function that sets it back.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func SetGOARCH(arch string) (func(), error) {
	old, had := os.LookupEnv("GOARCH")

	if err := os.Setenv("GOARCH", arch); err != nil {
		return nil, fmt.Errorf("setenv: %w", err)
	}

	return func() {
		if had {
			_ = os.Setenv("GOARCH", old)
		} else {
			_ = os.Unsetenv("GOARCH")
		}
	}, nil
}
