package x86

import (
	"context"
	"encoding/hex"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/gen/internal/core"
)

// GoTable is what the Go assembler knows: its mnemonics, and for each Intel mnemonic the
// Go mnemonics that encode it, read from the encoding tests of the Go assembler.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type GoTable struct {
	root  string
	known map[string]bool
	names map[string][]string
}

// LoadGoTable reads the mnemonics and the encoding tests of the Go toolchain that builds
// the module.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func LoadGoTable(ctx context.Context, work string) (*GoTable, error) {
	root, err := core.RunOutput(ctx, core.GoCommand, "env", "GOROOT")
	if err != nil {
		return nil, err
	}

	t := &GoTable{
		root:  strings.TrimSpace(root),
		known: map[string]bool{},
		names: map[string][]string{},
	}

	anames, err := core.ReadFile(filepath.Join(t.root, "src/cmd/internal/obj/x86/anames.go"))
	if err != nil {
		return nil, err
	}

	quoted := regexp.MustCompile(`"([A-Z0-9]+)"`)
	for _, m := range quoted.FindAllStringSubmatch(string(anames), -1) {
		t.known[m[1]] = true
	}

	return t, t.ReadTests(ctx, work)
}

// ReadTests pairs each Go instruction of the encoding tests with the Intel mnemonic that
// objdump gives for its machine code.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *GoTable) ReadTests(ctx context.Context, work string) error {
	dir := filepath.Join(t.root, "src/cmd/asm/internal/asm/testdata")
	files, _ := core.Glob(filepath.Join(dir, "avx512enc", "*.s"))
	files = append(
		files,
		filepath.Join(dir, "amd64enc.s"),
		filepath.Join(dir, "amd64enc_extra.s"),
	)

	var (
		blob []byte
		goAt = map[int]string{}
		line = regexp.MustCompile(`^\t([A-Z][A-Z0-9.]*)\b.*//\s*([0-9a-f]+)\s*$`)
	)

	for _, f := range files {
		text, err := core.ReadFile(f)
		if err != nil {
			return err
		}

		for l := range strings.SplitSeq(string(text), "\n") {
			m := line.FindStringSubmatch(l)
			if m == nil {
				continue
			}

			code, err := hex.DecodeString(m[2])
			if err != nil {
				continue
			}

			mnem, _, _ := strings.Cut(m[1], ".")
			goAt[len(blob)] = mnem
			blob = append(blob, code...)
		}
	}

	return t.Decode(ctx, work, blob, goAt)
}

// Decode disassembles the machine code of the tests and records the Go mnemonic of each
// Intel mnemonic.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *GoTable) Decode(
	ctx context.Context,
	work string,
	blob []byte,
	goAt map[int]string,
) error {
	bin := filepath.Join(work, "gotests.bin")
	if err := core.MakeDir(work); err != nil {
		return err
	}

	if err := core.WriteFile(bin, blob); err != nil {
		return err
	}

	dump, err := core.RunOutput(ctx, "objdump", "-D", "-b", "binary", "-m", "i386:x86-64",
		"-M", "intel", "--insn-width=16", bin)
	if err != nil {
		return err
	}

	re := regexp.MustCompile(`^\s*([0-9a-f]+):\t[0-9a-f ]+\t(.*)$`)
	for l := range strings.SplitSeq(dump, "\n") {
		m := re.FindStringSubmatch(l)
		if m == nil {
			continue
		}

		off, _ := strconv.ParseInt(m[1], 16, 64)

		goName, ok := goAt[int(off)]
		if !ok {
			continue
		}

		intel := IntelMnemonic(m[2])
		if !slices.Contains(t.names[intel], goName) {
			t.names[intel] = append(t.names[intel], goName)
		}
	}

	return nil
}

// IntelMnemonic gives the mnemonic of an objdump line, after any prefixes.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func IntelMnemonic(text string) string {
	prefixes := map[string]bool{
		"rex": true, "rex.W": true, "data16": true, "lock": true, PrefixEVEX: true,
		PrefixVEX: true, "rep": true, "repz": true, "repnz": true, "cs": true, "ds": true,
	}

	for f := range strings.FieldsSeq(text) {
		if !prefixes[f] && !strings.HasPrefix(f, "rex.") {
			return f
		}
	}

	return ""
}
